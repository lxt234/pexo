"""llama.cpp backend adapter supporting Nvidia CUDA, AMD ROCm, Intel SYCL, Vulkan, OpenCL & CPU.

In real RPC mode:
  * this node runs `rpc-server` so peers can offload model layers to its GPU/RAM
  * the coordinating node runs `llama-server -m <gguf> --rpc <peer1>,<peer2>,...`
  * generation uses llama-server's OpenAI-compatible HTTP API (real tokens)

Without a GGUF model and llama.cpp binaries, the engine falls back to
`SimulatedPipelineEngine` so cluster wiring stays testable.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import time
from typing import AsyncIterator, Dict, List, Optional

from ..state import Shard
from .base import InferenceEngine, ShardExecutionResult
from .distributed_sim import SimulatedPipelineEngine
from .rpc_runtime import (
    DEFAULT_LLAMA_PORT,
    LlamaServerClient,
    LlamaServerProcess,
    RpcWorkerProcess,
    default_rpc_port,
    find_llama_server_binary,
    find_rpc_server_binary,
)

logger = logging.getLogger("pexo.engine.llamacpp")

BACKEND_ENV_HINTS: Dict[str, Dict[str, str]] = {
    "cuda": {"CMAKE_ARGS": "-DGGML_CUDA=on", "GGML_BACKEND": "CUDA"},
    "rocm": {"CMAKE_ARGS": "-DGGML_HIP=on", "GGML_BACKEND": "ROCm/HIP"},
    "sycl": {"CMAKE_ARGS": "-DGGML_SYCL=on", "GGML_BACKEND": "Intel SYCL/oneAPI"},
    "vulkan": {"CMAKE_ARGS": "-DGGML_VULKAN=on", "GGML_BACKEND": "Vulkan (Nvidia/AMD/Intel/Android)"},
    "opencl": {"CMAKE_ARGS": "-DGGML_CLBLAST=on", "GGML_BACKEND": "OpenCL"},
    "cpu": {"CMAKE_ARGS": "", "GGML_BACKEND": "CPU"},
}


class LlamaCppEngine(InferenceEngine):
    """Wraps llama.cpp RPC workers and `llama-server` across GPU vendors."""

    name = "llamacpp"

    def __init__(
        self,
        backend: str = "vulkan",
        model_path: Optional[str] = None,
        binary_path: Optional[str] = None,
        n_gpu_layers: int = -1,
        rpc_port: Optional[int] = None,
        rpc_server_path: Optional[str] = None,
        rpc_peers: Optional[List[str]] = None,
        server_url: Optional[str] = None,
        auto_start_rpc: bool = True,
        rpc_host: str = "0.0.0.0",
        rpc_advertise_host: str = "127.0.0.1",
        llama_port: int = DEFAULT_LLAMA_PORT,
    ) -> None:
        super().__init__(backend=backend)
        self.model_path = model_path
        self.binary_path = binary_path or find_llama_server_binary()
        self.n_gpu_layers = n_gpu_layers
        self.server_url = server_url.rstrip("/") if server_url else None
        self.auto_start_rpc = auto_start_rpc
        self.rpc_peers: List[str] = list(dict.fromkeys(rpc_peers or []))
        self._fallback = SimulatedPipelineEngine(backend=backend)

        self.rpc_port = rpc_port if rpc_port is not None else default_rpc_port()
        self.rpc_advertise_host = rpc_advertise_host
        self.rpc_worker = RpcWorkerProcess(
            port=self.rpc_port,
            host=rpc_host,
            binary_path=rpc_server_path or find_rpc_server_binary(),
        )
        self._llama_server = LlamaServerProcess(
            model_path=model_path or "model.gguf",
            binary_path=self.binary_path,
            port=llama_port,
            n_gpu_layers=n_gpu_layers,
        )

    @property
    def is_real_rpc(self) -> bool:
        """True only when a GGUF model and a real llama.cpp server are available."""
        return bool(self.model_path and (self.server_url or self.binary_path))

    @property
    def rpc_endpoint(self) -> Optional[str]:
        if self.rpc_worker.binary_path is None:
            return None
        return f"{self.rpc_advertise_host}:{self.rpc_port}"

    @staticmethod
    def has_python_bindings() -> bool:
        return importlib.util.find_spec("llama_cpp") is not None

    def start(self) -> bool:
        """Start this node's RPC worker so peers can offload layers here."""
        if not self.is_real_rpc or not self.auto_start_rpc:
            return False
        return self.rpc_worker.start()

    def stop(self) -> None:
        self.rpc_worker.stop()
        self._llama_server.stop()

    def configure_rpc_peers(self, peers: List[str]) -> None:
        """Update the `--rpc` worker list; restart llama-server if it is already live."""
        normalized = list(dict.fromkeys(p for p in peers if p))
        if normalized == self.rpc_peers:
            return
        logger.info("Updating llama.cpp RPC peers: %s -> %s", self.rpc_peers, normalized)
        self.rpc_peers = normalized
        if self._llama_server.is_running and normalized:
            self._llama_server.start(normalized)

    def ensure_llama_server(self) -> Optional[str]:
        """Return the base URL of a healthy llama-server, starting it if needed."""
        if not self.is_real_rpc:
            return None
        if self.server_url:
            return self.server_url if LlamaServerClient.is_healthy(self.server_url) else None
        return self._llama_server.base_url if self._llama_server.start(self.rpc_peers) else None

    def build_server_command(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_LLAMA_PORT,
        rpc_peers: Optional[List[str]] = None,
    ) -> List[str]:
        """Build a ready-to-run `llama-server` command with GPU offload & RPC clustering."""
        cmd = self._llama_server.build_command(rpc_peers if rpc_peers is not None else self.rpc_peers)
        # Respect explicit host/port overrides when callers use the legacy signature.
        if host != "127.0.0.1" or port != DEFAULT_LLAMA_PORT:
            for i, arg in enumerate(cmd):
                if arg == "--host" and i + 1 < len(cmd):
                    cmd[i + 1] = host
                elif arg == "--port" and i + 1 < len(cmd):
                    cmd[i + 1] = str(port)
        return cmd

    async def forward_shard(
        self,
        shard: Shard,
        request_id: str,
        prompt: str,
        activation: Optional[List[float]] = None,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> ShardExecutionResult:
        if not self.is_real_rpc:
            return await self._fallback.forward_shard(
                shard=shard,
                request_id=request_id,
                prompt=prompt,
                activation=activation,
                hop_trace=hop_trace,
            )

        # Real RPC mode: llama.cpp owns layer tensors and activation passing.
        # pexo records the actual RPC worker responsible for this layer range.
        t0 = time.perf_counter()
        trace = list(hop_trace or [])
        trace.append(
            {
                "node_id": shard.node_id,
                "backend": f"rpc:{self.backend}",
                "layers": f"{shard.start_layer}-{shard.end_layer - 1}",
                "layer_count": shard.layer_count,
                "rpc_endpoint": self.rpc_endpoint,
                "engine": "llamacpp-rpc",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        )
        # Actual token generation happens once in `stream_generate`, after the
        # complete `--rpc` worker list has been assembled from the shard ring.
        return ShardExecutionResult(
            request_id=request_id,
            model_id=shard.model_id,
            shard_node_id=shard.node_id,
            backend=f"rpc:{self.backend}",
            start_layer=shard.start_layer,
            end_layer=shard.end_layer,
            activation=[],
            hop_trace=trace,
        )

    async def stream_generate(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int = 128,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> AsyncIterator[str]:
        if not self.is_real_rpc:
            if self.has_python_bindings() and self.model_path:
                def _load_and_gen() -> List[str]:
                    from llama_cpp import Llama  # type: ignore

                    llm = Llama(model_path=self.model_path, n_gpu_layers=self.n_gpu_layers, verbose=False)
                    out = llm(prompt, max_tokens=max_tokens, echo=False)
                    return out["choices"][0]["text"].split(" ")

                words = await asyncio.to_thread(_load_and_gen)
                for idx, word in enumerate(words):
                    yield ("" if idx == 0 else " ") + word
                return

            async for chunk in self._fallback.stream_generate(
                prompt=prompt,
                model_id=model_id,
                max_tokens=max_tokens,
                hop_trace=hop_trace,
            ):
                yield chunk
            return

        base_url = self.ensure_llama_server()
        if base_url is None:
            raise RuntimeError(
                "llama-server is not reachable; cannot stream real RPC inference. "
                "Check --model / PEXO_LLAMA_SERVER / rpc-server availability."
            )
        iterator = LlamaServerClient.chat_completion_stream(base_url, prompt, max_tokens)
        while True:
            chunk = await asyncio.to_thread(next, iterator, None)
            if chunk is None:
                break
            yield chunk
