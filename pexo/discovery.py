"""Decentralized P2P discovery for pexo (UDP broadcast/multicast + static peer seeds).

Supports:
- Zero-config LAN auto-discovery via UDP broadcast on port 52416
- Static peer seeding (`--peers host1:52415,host2:52415`) for Android hotspots, VPNs,
  containers, or networks where UDP broadcast/multicast is blocked
- Periodic HTTP heartbeats with RTT measurement and stale-peer eviction
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
import urllib.error
import urllib.request
from typing import Awaitable, Callable, List, Optional, Tuple

logger = logging.getLogger("pexo.discovery")

DISCOVERY_UDP_PORT = 52416
DISCOVERY_MAGIC = "pexo.announce.v1"


def parse_peer_list(raw: Optional[str]) -> List[Tuple[str, int]]:
    """Parse a comma-separated list of `host:port` peers."""
    if not raw:
        return []
    peers: List[Tuple[str, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            host, port_s = item.rsplit(":", 1)
            try:
                peers.append((host.strip(), int(port_s.strip())))
            except ValueError:
                continue
        else:
            peers.append((item, 52415))
    return peers


def http_post_json_sync(url: str, payload: dict, timeout: float = 4.0) -> Tuple[Optional[dict], float]:
    """Perform a synchronous JSON POST and return `(response_dict, rtt_ms)`."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            rtt = (time.perf_counter() - t0) * 1000.0
            return (json.loads(raw) if raw else {}), round(rtt, 2)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None, round((time.perf_counter() - t0) * 1000.0, 2)


class _DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, node_id: str, on_peer: Callable[[str, int, str], None]) -> None:
        self.node_id = node_id
        self.on_peer = on_peer

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        try:
            msg = json.loads(data.decode("utf-8"))
        except Exception:
            return
        if msg.get("magic") != DISCOVERY_MAGIC:
            return
        peer_id = str(msg.get("node_id", ""))
        if not peer_id or peer_id == self.node_id:
            return
        port = int(msg.get("port", 52415))
        host = str(msg.get("host") or addr[0])
        if host in ("0.0.0.0", "::", ""):
            host = addr[0]
        self.on_peer(host, port, peer_id)


class PeerDiscovery:
    """Runs LAN UDP broadcast discovery + heartbeat synchronization."""

    def __init__(
        self,
        node_id: str,
        advertise_host: str,
        http_port: int,
        static_peers: Optional[List[Tuple[str, int]]] = None,
        enable_udp: bool = True,
        udp_port: int = DISCOVERY_UDP_PORT,
        heartbeat_interval: float = 3.0,
    ) -> None:
        self.node_id = node_id
        self.advertise_host = advertise_host
        self.http_port = http_port
        self.static_peers: List[Tuple[str, int]] = list(static_peers or [])
        self.discovered_peers: set[Tuple[str, int]] = set(self.static_peers)
        self.enable_udp = enable_udp
        self.udp_port = udp_port
        self.heartbeat_interval = heartbeat_interval

        self._transport: Optional[asyncio.DatagramTransport] = None
        self._tasks: List[asyncio.Task] = []
        self._running = False

    def known_peers(self) -> List[Tuple[str, int]]:
        return sorted(self.discovered_peers)

    def add_peer(self, host: str, port: int) -> None:
        if host in ("0.0.0.0", "::", ""):
            return
        if (host, port) == (self.advertise_host, self.http_port):
            return
        self.discovered_peers.add((host, port))

    def _on_udp_peer(self, host: str, port: int, _peer_id: str) -> None:
        self.add_peer(host, port)

    async def start(self, on_sync_tick: Callable[[], Awaitable[None]]) -> None:
        self._running = True
        if self.enable_udp:
            await self._start_udp()
            self._tasks.append(asyncio.create_task(self._announce_loop()))
        self._tasks.append(asyncio.create_task(self._heartbeat_loop(on_sync_tick)))

    async def _start_udp(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            if hasattr(socket, "SO_REUSEPORT"):
                try:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                except OSError:
                    pass
            sock.bind(("", self.udp_port))
            sock.setblocking(False)
            self._transport, _ = await loop.create_datagram_endpoint(
                lambda: _DiscoveryProtocol(self.node_id, self._on_udp_peer),
                sock=sock,
            )
        except OSError as exc:
            logger.debug("UDP discovery unavailable (%s); continuing with static/HTTP peers.", exc)
            self._transport = None

    async def _announce_loop(self) -> None:
        payload = json.dumps(
            {
                "magic": DISCOVERY_MAGIC,
                "node_id": self.node_id,
                "host": self.advertise_host,
                "port": self.http_port,
            }
        ).encode("utf-8")
        while self._running:
            if self._transport is not None:
                try:
                    self._transport.sendto(payload, ("255.255.255.255", self.udp_port))
                except OSError:
                    pass
            await asyncio.sleep(self.heartbeat_interval)

    async def _heartbeat_loop(self, on_sync_tick: Callable[[], Awaitable[None]]) -> None:
        while self._running:
            try:
                await on_sync_tick()
            except Exception as exc:
                logger.debug("Heartbeat sync error: %s", exc)
            await asyncio.sleep(self.heartbeat_interval)

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        self._tasks.clear()
        if self._transport is not None:
            self._transport.close()
            self._transport = None
