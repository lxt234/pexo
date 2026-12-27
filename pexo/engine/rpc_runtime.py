"""llama.cpp native RPC runtime for real multi-node layer offload.

pexo discovers nodes and computes memory-weighted layer shards; llama.cpp performs
the actual tensor computation via its native RPC protocol:

  * every compute node runs `rpc-server -H <host> -p <port>`
  * the coordinating node runs `llama-server -m <model.gguf> --rpc <h1:p1>,<h2:p2>,...`
  * clients talk to the coordinator's OpenAI-compatible HTTP API

This module is pure stdlib so it works unchanged on Linux and Android (Termux).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from typing import Dict, Iterator, List, Optional

logger = logging.getLogger("pexo.engine.rpc")

DEFAULT_RPC_PORT = 50052
DEFAULT_LLAMA_PORT = 8080


def find_rpc_server_binary() -> Optional[str]:
    """Locate an `rpc-server` executable, honoring PEXO_RPC_SERVER override."""
    override = os.environ.get("PEXO_RPC_SERVER")
    if override:
        return override
    return shutil.which("rpc-server")


def find_llama_server_binary() -> Optional[str]:
    """Locate a `llama-server` executable, honoring PEXO_LLAMA_SERVER override."""
    override = os.environ.get("PEXO_LLAMA_SERVER")
    if override:
        return override
    return shutil.which("llama-server")


def default_rpc_port() -> int:
    try:
        return int(os.environ.get("PEXO_RPC_PORT", str(DEFAULT_RPC_PORT)))
    except ValueError:
        return DEFAULT_RPC_PORT


def port_is_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class RpcWorkerProcess:
    """Manage a local `rpc-server` process that offloads tensor layers for peers."""

    def __init__(
        self,
        port: int = DEFAULT_RPC_PORT,
        host: str = "0.0.0.0",
        binary_path: Optional[str] = None,
        startup_timeout: float = 5.0,
    ) -> None:
        self.port = port
        self.host = host
        self.binary_path = binary_path or find_rpc_server_binary()
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen] = None

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def endpoint(self) -> str:
        return f"{self.port}"

    def build_command(self) -> List[str]:
        return [self.binary_path or "rpc-server", "-H", self.host, "-p", str(self.port)]

    def start(self) -> bool:
        if self.is_running:
            return True
        if not self.binary_path:
            logger.info("rpc-server binary not found; this node will not serve remote layers.")
            return False
        cmd = self.build_command()
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            logger.warning("Failed to launch rpc-server (%s): %s", " ".join(cmd), exc)
            self._proc = None
            return False

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                logger.warning("rpc-server exited early with code %s", self._proc.returncode)
                self._proc = None
                return False
            if port_is_open("127.0.0.1", self.port, timeout=0.3):
                logger.info("rpc-server listening on %s:%s", self.host, self.port)
                return True
            time.sleep(0.1)
        logger.warning("rpc-server on port %s did not become ready in time", self.port)
        return False

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        self._proc = None


class LlamaServerProcess:
    """Manage a `llama-server` process with `--rpc` layer offload to remote workers."""

    def __init__(
        self,
        model_path: str,
        binary_path: Optional[str] = None,
        port: int = DEFAULT_LLAMA_PORT,
        host: str = "127.0.0.1",
        n_gpu_layers: int = -1,
        startup_timeout: float = 30.0,
    ) -> None:
        self.model_path = model_path
        self.binary_path = binary_path or find_llama_server_binary()
        self.port = port
        self.host = host
        self.n_gpu_layers = n_gpu_layers
        self.startup_timeout = startup_timeout
        self.rpc_peers: List[str] = []
        self._proc: Optional[subprocess.Popen] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def build_command(self, rpc_peers: Optional[List[str]] = None) -> List[str]:
        peers = list(rpc_peers if rpc_peers is not None else self.rpc_peers)
        cmd = [
            self.binary_path or "llama-server",
            "-m",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-ngl",
            str(self.n_gpu_layers),
        ]
        if peers:
            cmd.extend(["--rpc", ",".join(peers)])
        return cmd

    def start(self, rpc_peers: Optional[List[str]] = None) -> bool:
        peers = list(rpc_peers if rpc_peers is not None else self.rpc_peers)
        if self.is_running and peers == self.rpc_peers:
            return True
        if self.is_running:
            self.stop()
        if not self.binary_path:
            logger.info("llama-server binary not found; cannot start real RPC inference.")
            return False
        self.rpc_peers = peers
        cmd = self.build_command(peers)
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            logger.warning("Failed to launch llama-server (%s): %s", " ".join(cmd), exc)
            self._proc = None
            return False

        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                logger.warning("llama-server exited early with code %s", self._proc.returncode)
                self._proc = None
                return False
            if LlamaServerClient.is_healthy(self.base_url):
                logger.info("llama-server ready at %s with RPC peers %s", self.base_url, peers)
                return True
            time.sleep(0.2)
        logger.warning("llama-server at %s did not become healthy in time", self.base_url)
        return False

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        self._proc = None


class LlamaServerClient:
    """Minimal stdlib HTTP client for a running `llama-server` (OpenAI-compatible)."""

    @staticmethod
    def is_healthy(base_url: str, timeout: float = 1.0) -> bool:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=timeout) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    @staticmethod
    def _post_json(base_url: str, path: str, payload: dict, timeout: float) -> urllib.response.addinfourl:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream, application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    @classmethod
    def chat_completion(
        cls, base_url: str, prompt: str, max_tokens: int = 128, timeout: float = 120.0
    ) -> str:
        with cls._post_json(
            base_url,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout,
        ) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        choices = data.get("choices") or []
        if choices:
            return str((choices[0].get("message") or {}).get("content", ""))
        return str(data.get("content", ""))

    @classmethod
    def chat_completion_stream(
        cls, base_url: str, prompt: str, max_tokens: int = 128, timeout: float = 120.0
    ) -> Iterator[str]:
        with cls._post_json(
            base_url,
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "stream": True,
            },
            timeout,
        ) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                chunk = delta.get("content")
                if chunk:
                    yield str(chunk)


def format_rpc_endpoints(endpoints: Dict[str, int], host_override: Optional[str] = None) -> List[str]:
    """Turn `{node_id: rpc_port}` into `host:port` entries for `llama-server --rpc`.

    `host_override` is used by the coordinator when node hostnames are added externally;
    pexo passes full `host:port` strings via `rpc_peers` instead when available.
    """
    out: List[str] = []
    for host, port in sorted(endpoints.items()):
        h = host_override or host
        out.append(f"{h}:{port}")
    return out
