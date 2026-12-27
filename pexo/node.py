"""Unified PexoNode orchestrator tying together profiling, P2P state, partitioning, and inference."""

from __future__ import annotations

import asyncio
import logging
import socket
import time
import uuid
from typing import AsyncIterator, Dict, List, Optional, Tuple

from .discovery import PeerDiscovery, http_post_json_sync
from .engine import DEFAULT_LLAMA_PORT, InferenceEngine, ShardExecutionResult, create_engine
from .engine.rpc_runtime import default_rpc_port
from .hardware import DeviceCapabilities, probe_device_capabilities
from .models import ModelCard, get_model, list_models
from .partitioning import RingMemoryWeightedPartitioningStrategy
from .state import (
    ClusterEvent,
    ClusterState,
    ModelInstance,
    NodeInfo,
    Shard,
    apply_event,
)

logger = logging.getLogger("pexo.node")


def detect_advertise_host(bind_host: str) -> str:
    if bind_host not in ("0.0.0.0", "::", ""):
        return bind_host
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class PexoNode:
    """A peer-to-peer node in a pexo distributed inference cluster."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 52415,
        node_id: Optional[str] = None,
        advertise_host: Optional[str] = None,
        static_peers: Optional[List[Tuple[str, int]]] = None,
        backend: str = "auto",
        model_path: Optional[str] = None,
        enable_udp: bool = True,
        peer_timeout_s: float = 15.0,
        heartbeat_interval_s: float = 2.5,
        capabilities: Optional[DeviceCapabilities] = None,
        rpc_port: Optional[int] = None,
        rpc_server_path: Optional[str] = None,
        llama_server_url: Optional[str] = None,
        auto_start_rpc: bool = True,
        llama_port: int = DEFAULT_LLAMA_PORT,
    ) -> None:
        self.bind_host = host
        self.port = port
        self.advertise_host = advertise_host or detect_advertise_host(host)
        self.capabilities = capabilities or probe_device_capabilities(forced_backend=backend)
        self.node_id = node_id or f"{self.capabilities.hostname}-{uuid.uuid4().hex[:8]}"
        self.peer_timeout_s = peer_timeout_s
        self.model_path = model_path
        self.rpc_port = (
            rpc_port
            if rpc_port is not None
            else (self.capabilities.rpc_port or default_rpc_port())
        )
        self.llama_server_url = llama_server_url

        self.engine: InferenceEngine = create_engine(
            backend=self.capabilities.preferred_backend,
            model_path=model_path,
            llama_server_path=self.capabilities.llama_server_path,
            rpc_port=self.rpc_port,
            rpc_server_path=rpc_server_path,
            server_url=llama_server_url,
            auto_start_rpc=auto_start_rpc,
            rpc_advertise_host=self.advertise_host,
            llama_port=llama_port,
        )
        self.partitioner = RingMemoryWeightedPartitioningStrategy()
        self.discovery = PeerDiscovery(
            node_id=self.node_id,
            advertise_host=self.advertise_host,
            http_port=self.port,
            static_peers=static_peers,
            enable_udp=enable_udp,
            heartbeat_interval=heartbeat_interval_s,
        )

        self.state = ClusterState()
        self._lock = asyncio.Lock()
        self._register_self()

    @property
    def is_real_rpc(self) -> bool:
        return bool(getattr(self.engine, "is_real_rpc", False))

    @property
    def rpc_endpoint(self) -> Optional[str]:
        return getattr(self.engine, "rpc_endpoint", None)

    @property
    def self_info(self) -> NodeInfo:
        return NodeInfo(
            node_id=self.node_id,
            host=self.advertise_host,
            port=self.port,
            capabilities=self.capabilities,
            last_seen=time.time(),
            status="online",
            rpc_port=self.rpc_port if self.rpc_endpoint else None,
        )

    def _register_self(self) -> None:
        ev = ClusterEvent(
            event_type="node_joined",
            payload=self.self_info.to_dict(),
            origin_node_id=self.node_id,
            event_id=uuid.uuid4().hex,
        )
        self.state = apply_event(self.state, ev)

    async def apply_remote_event(self, event: ClusterEvent) -> bool:
        async with self._lock:
            before = self.state.seq
            self.state = apply_event(self.state, event)
            # Track discovered peer addresses automatically.
            if event.event_type in ("node_joined", "node_heartbeat"):
                host = event.payload.get("host")
                port = event.payload.get("port")
                nid = event.payload.get("node_id")
                if host and port and nid and nid != self.node_id:
                    self.discovery.add_peer(str(host), int(port))
            return self.state.seq != before

    async def broadcast_event(self, event: ClusterEvent) -> None:
        peers = [
            n
            for n in self.state.nodes.values()
            if n.node_id != self.node_id and n.status == "online"
        ]
        if not peers:
            return
        payload = event.to_dict()
        await asyncio.gather(
            *[
                asyncio.to_thread(http_post_json_sync, f"{peer.base_url}/p2p/event", payload, 3.0)
                for peer in peers
            ],
            return_exceptions=True,
        )

    async def sync_with_peers(self) -> None:
        """Send heartbeats to known peers, merge their states, and prune dead nodes."""
        my_dict = self.self_info.to_dict()
        peers = self.discovery.known_peers()
        for peer_node in list(self.state.nodes.values()):
            if peer_node.node_id != self.node_id:
                addr = (peer_node.host, peer_node.port)
                if addr not in peers:
                    peers.append(addr)

        for host, port in peers:
            if (host, port) == (self.advertise_host, self.port):
                continue
            url = f"http://{host}:{port}/p2p/heartbeat"
            resp, rtt_ms = await asyncio.to_thread(
                http_post_json_sync,
                url,
                {"sender": my_dict, "instances": {k: v.to_dict() for k, v in self.state.instances.items()}},
                2.5,
            )
            if not resp:
                continue
            sender = resp.get("node")
            if isinstance(sender, dict) and sender.get("node_id") != self.node_id:
                sender["rtt_ms"] = rtt_ms
                sender["last_seen"] = time.time()
                ev = ClusterEvent(
                    event_type="node_heartbeat",
                    payload=sender,
                    origin_node_id=str(sender["node_id"]),
                    event_id=uuid.uuid4().hex,
                )
                await self.apply_remote_event(ev)

            # Merge any known peers and placed model instances from the responder.
            remote_nodes = resp.get("nodes", {})
            if isinstance(remote_nodes, dict):
                for rn_id, rn in remote_nodes.items():
                    if rn_id == self.node_id or not isinstance(rn, dict):
                        continue
                    self.discovery.add_peer(str(rn.get("host", "")), int(rn.get("port", 52415)))
            remote_instances = resp.get("instances", {})
            if isinstance(remote_instances, dict):
                for iid, inst_dict in remote_instances.items():
                    if iid not in self.state.instances and isinstance(inst_dict, dict):
                        ev = ClusterEvent(
                            event_type="instance_placed",
                            payload=inst_dict,
                            origin_node_id=self.node_id,
                            event_id=f"sync-{iid}-{uuid.uuid4().hex[:6]}",
                        )
                        await self.apply_remote_event(ev)

        # Refresh self heartbeat and evict timed-out peers.
        now = time.time()
        async with self._lock:
            self.state = apply_event(
                self.state,
                ClusterEvent(
                    event_type="node_heartbeat",
                    payload=my_dict,
                    origin_node_id=self.node_id,
                    event_id=uuid.uuid4().hex,
                ),
            )
            stale_ids = [
                nid
                for nid, n in self.state.nodes.items()
                if nid != self.node_id and (now - n.last_seen) > self.peer_timeout_s
            ]
            for sid in stale_ids:
                self.state = apply_event(
                    self.state,
                    ClusterEvent(
                        event_type="node_left",
                        payload={"node_id": sid},
                        origin_node_id=self.node_id,
                        event_id=uuid.uuid4().hex,
                    ),
                )

    async def handle_heartbeat(self, payload: dict) -> dict:
        sender = payload.get("sender")
        if isinstance(sender, dict) and sender.get("node_id") != self.node_id:
            sender["last_seen"] = time.time()
            ev = ClusterEvent(
                event_type="node_heartbeat",
                payload=sender,
                origin_node_id=str(sender["node_id"]),
                event_id=uuid.uuid4().hex,
            )
            await self.apply_remote_event(ev)

        remote_instances = payload.get("instances", {})
        if isinstance(remote_instances, dict):
            for iid, inst_dict in remote_instances.items():
                if iid not in self.state.instances and isinstance(inst_dict, dict):
                    ev = ClusterEvent(
                        event_type="instance_placed",
                        payload=inst_dict,
                        origin_node_id=self.node_id,
                        event_id=f"hb-{iid}-{uuid.uuid4().hex[:6]}",
                    )
                    await self.apply_remote_event(ev)

        return {
            "node": self.self_info.to_dict(),
            "nodes": {nid: n.to_dict() for nid, n in self.state.nodes.items()},
            "instances": {iid: inst.to_dict() for iid, inst in self.state.instances.items()},
            "leader_id": self.state.leader_id,
        }

    async def place_model(self, model_id: str, quant: Optional[str] = None) -> ModelInstance:
        card = get_model(model_id)
        if card is None:
            # Allow arbitrary custom model IDs with sensible defaults.
            card = ModelCard(
                id=model_id,
                family="custom",
                parameters_b=7.0,
                n_layers=32,
                hidden_size=4096,
                context_length=32768,
                default_quant=quant or "q4_k_m",
            )
        chosen_quant = (quant or card.default_quant).lower()
        shards = self.partitioner.partition(self.state.online_nodes(), card, chosen_quant)
        inst = ModelInstance(
            instance_id=f"{card.id}-{uuid.uuid4().hex[:8]}",
            model_id=card.id,
            quant=chosen_quant,
            shards=shards,
            status="ready",
        )
        ev = ClusterEvent(
            event_type="instance_placed",
            payload=inst.to_dict(),
            origin_node_id=self.node_id,
            event_id=uuid.uuid4().hex,
        )
        await self.apply_remote_event(ev)
        await self.broadcast_event(ev)
        return inst

    async def remove_instance(self, instance_id: str) -> bool:
        if instance_id not in self.state.instances:
            return False
        ev = ClusterEvent(
            event_type="instance_removed",
            payload={"instance_id": instance_id},
            origin_node_id=self.node_id,
            event_id=uuid.uuid4().hex,
        )
        await self.apply_remote_event(ev)
        await self.broadcast_event(ev)
        return True

    def get_or_plan_shards(self, model_id: str) -> List[Shard]:
        # Reuse existing placed instance for this model if present.
        for inst in self.state.instances.values():
            if inst.model_id == model_id and inst.shards:
                return inst.shards
        card = get_model(model_id) or ModelCard(
            id=model_id,
            family="custom",
            parameters_b=7.0,
            n_layers=32,
            hidden_size=4096,
            context_length=32768,
        )
        return self.partitioner.partition(self.state.online_nodes(), card)

    def remote_rpc_peers(self) -> List[str]:
        """Collect `host:rpc_port` endpoints of remote online RPC workers."""
        peers: List[str] = []
        for peer in self.state.online_nodes():
            if peer.node_id == self.node_id or not peer.rpc_port:
                continue
            peers.append(f"{peer.host}:{peer.rpc_port}")
        return list(dict.fromkeys(peers))

    def configure_engine_rpc(self, extra_peers: Optional[List[str]] = None) -> None:
        if not self.is_real_rpc:
            return
        configure = getattr(self.engine, "configure_rpc_peers", None)
        if configure is None:
            return
        peers = self.remote_rpc_peers() + list(extra_peers or [])
        configure(peers)

    async def execute_pipeline(self, model_id: str, prompt: str) -> ShardExecutionResult:
        """Run real llama.cpp RPC inference, or simulated activation flow as fallback."""
        if self.is_real_rpc:
            return await self._execute_rpc_pipeline(model_id=model_id, prompt=prompt)
        return await self._execute_simulated_pipeline(model_id=model_id, prompt=prompt)

    async def _execute_rpc_pipeline(self, model_id: str, prompt: str) -> ShardExecutionResult:
        """Coordinate llama-server with `--rpc` workers discovered from shard placement."""
        request_id = f"rpc-{uuid.uuid4().hex[:10]}"
        shards = self.get_or_plan_shards(model_id)
        self.configure_engine_rpc()
        hop_trace: List[Dict[str, object]] = []
        discovered_peers: List[str] = []
        last_result: Optional[ShardExecutionResult] = None

        for shard in shards:
            if shard.node_id == self.node_id or shard.node_id not in self.state.nodes:
                last_result = await self.engine.forward_shard(
                    shard=shard,
                    request_id=request_id,
                    prompt=prompt,
                    hop_trace=hop_trace,
                )
                hop_trace = list(last_result.hop_trace)
            else:
                peer = self.state.nodes[shard.node_id]
                resp, _ = await asyncio.to_thread(
                    http_post_json_sync,
                    f"{peer.base_url}/p2p/forward_shard",
                    {
                        "shard": shard.to_dict(),
                        "request_id": request_id,
                        "prompt": prompt,
                        "activation": [],
                        "hop_trace": hop_trace,
                    },
                    10.0,
                )
                if not resp or "hop_trace" not in resp:
                    raise RuntimeError(
                        f"RPC peer {peer.node_id} ({peer.base_url}) unreachable during real inference; "
                        "refusing to fabricate activations."
                    )
                endpoint = resp.get("rpc_endpoint")
                if endpoint:
                    discovered_peers.append(str(endpoint))
                hop_trace = list(resp.get("hop_trace", hop_trace))
                last_result = ShardExecutionResult(
                    request_id=request_id,
                    model_id=model_id,
                    shard_node_id=shard.node_id,
                    backend=str(resp.get("backend", shard.backend)),
                    start_layer=shard.start_layer,
                    end_layer=shard.end_layer,
                    activation=[],
                    hop_trace=hop_trace,
                )

        self.configure_engine_rpc(discovered_peers)
        if last_result is None:
            fallback_shard = Shard(model_id=model_id, start_layer=0, end_layer=1, n_layers=1, node_id=self.node_id)
            last_result = await self.engine.forward_shard(fallback_shard, request_id, prompt)
        return last_result

    async def _execute_simulated_pipeline(self, model_id: str, prompt: str) -> ShardExecutionResult:
        """Pass activations sequentially through every node shard in the cluster ring."""
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        shards = self.get_or_plan_shards(model_id)
        activation: Optional[List[float]] = None
        hop_trace: List[Dict[str, object]] = []
        last_result: Optional[ShardExecutionResult] = None

        for shard in shards:
            if shard.node_id == self.node_id or shard.node_id not in self.state.nodes:
                last_result = await self.engine.forward_shard(
                    shard=shard,
                    request_id=request_id,
                    prompt=prompt,
                    activation=activation,
                    hop_trace=hop_trace,
                )
                activation = last_result.activation
                hop_trace = last_result.hop_trace
            else:
                peer = self.state.nodes[shard.node_id]
                resp, _ = await asyncio.to_thread(
                    http_post_json_sync,
                    f"{peer.base_url}/p2p/forward_shard",
                    {
                        "shard": shard.to_dict(),
                        "request_id": request_id,
                        "prompt": prompt,
                        "activation": activation,
                        "hop_trace": hop_trace,
                    },
                    10.0,
                )
                if resp and "activation" in resp:
                    activation = list(resp["activation"])
                    hop_trace = list(resp.get("hop_trace", hop_trace))
                    last_result = ShardExecutionResult(
                        request_id=request_id,
                        model_id=model_id,
                        shard_node_id=shard.node_id,
                        backend=str(resp.get("backend", shard.backend)),
                        start_layer=shard.start_layer,
                        end_layer=shard.end_layer,
                        activation=activation,
                        hop_trace=hop_trace,
                    )
                else:
                    # Graceful failover: execute locally if peer became unreachable mid-request.
                    logger.warning("Peer %s unreachable during shard forward; falling back locally.", peer.node_id)
                    last_result = await self.engine.forward_shard(
                        shard=shard,
                        request_id=request_id,
                        prompt=prompt,
                        activation=activation,
                        hop_trace=hop_trace,
                    )
                    activation = last_result.activation
                    hop_trace = last_result.hop_trace

        if last_result is None:
            fallback_shard = Shard(model_id=model_id, start_layer=0, end_layer=1, n_layers=1, node_id=self.node_id)
            last_result = await self.engine.forward_shard(fallback_shard, request_id, prompt)
        return last_result

    async def stream_chat(
        self,
        model_id: str,
        messages: List[dict],
        max_tokens: int = 128,
    ) -> Tuple[ShardExecutionResult, AsyncIterator[str]]:
        prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        result = await self.execute_pipeline(model_id=model_id, prompt=prompt)
        gen = self.engine.stream_generate(
            prompt=prompt,
            model_id=model_id,
            max_tokens=max_tokens,
            hop_trace=result.hop_trace,
        )
        return result, gen

    def models_payload(self) -> List[dict]:
        return [card.to_dict() for card in list_models()]

    async def start(self) -> None:
        if self.is_real_rpc:
            started = await asyncio.to_thread(self.engine.start)
            if started:
                logger.info("RPC worker ready at %s", self.rpc_endpoint)
        await self.discovery.start(self.sync_with_peers)

    async def stop(self) -> None:
        await self.discovery.stop()
        stop_engine = getattr(self.engine, "stop", None)
        if stop_engine is not None:
            await asyncio.to_thread(stop_engine)
        leave_ev = ClusterEvent(
            event_type="node_left",
            payload={"node_id": self.node_id},
            origin_node_id=self.node_id,
            event_id=uuid.uuid4().hex,
        )
        await self.broadcast_event(leave_ev)
