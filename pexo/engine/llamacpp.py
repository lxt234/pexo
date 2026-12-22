"""llama.cpp backend adapter supporting Nvidia CUDA, AMD ROCm, Intel SYCL, Vulkan, OpenCL & CPU."""

from __future__ import annotations

import asyncio
import importlib.util
from typing import AsyncIterator, Dict, List, Optional

from ..state import Shard
from .base import InferenceEngine, ShardExecutionResult
from .distributed_sim import SimulatedPipelineEngine


BACKEND_ENV_HINTS: Dict[str, Dict[str, str]] = {
    "cuda": {"CMAKE_ARGS": "-DGGML_CUDA=on", "GGML_BACKEND": "CUDA"},
    "rocm": {"CMAKE_ARGS": "-DGGML_HIP=on", "GGML_BACKEND": "ROCm/HIP"},
    "sycl": {"CMAKE_ARGS": "-DGGML_SYCL=on", "GGML_BACKEND": "Intel SYCL/oneAPI"},
    "vulkan": {"CMAKE_ARGS": "-DGGML_VULKAN=on", "GGML_BACKEND": "Vulkan (Nvidia/AMD/Intel/Android)"},
    "opencl": {"CMAKE_ARGS": "-DGGML_CLBLAST=on", "GGML_BACKEND": "OpenCL"},
    "cpu": {"CMAKE_ARGS": "", "GGML_BACKEND": "CPU"},
}


class LlamaCppEngine(InferenceEngine):
    """Wraps llama.cpp (via `llama-server` RPC or `llama-cpp-python`) across GPU vendors."""

    name = "llamacpp"

    def __init__(
        self,
        backend: str = "vulkan",
        model_path: Optional[str] = None,
        binary_path: Optional[str] = None,
        n_gpu_layers: int = -1,
    ) -> None:
        super().__init__(backend=backend)
        self.model_path = model_path
        self.binary_path = binary_path
        self.n_gpu_layers = n_gpu_layers
        self._fallback = SimulatedPipelineEngine(backend=backend)

    @staticmethod
    def has_python_bindings() -> bool:
        return importlib.util.find_spec("llama_cpp") is not None

    def build_server_command(self, host: str = "127.0.0.1", port: int = 8080, rpc_peers: Optional[List[str]] = None) -> List[str]:
        """Build a ready-to-run `llama-server` command with GPU offload & optional RPC clustering."""
        binary = self.binary_path or "llama-server"
        cmd = [
            binary,
            "-m",
            self.model_path or "model.gguf",
            "--host",
            host,
            "--port",
            str(port),
            "-ngl",
            str(self.n_gpu_layers),
        ]
        if rpc_peers:
            cmd.extend(["--rpc", ",".join(rpc_peers)])
        return cmd

    async def forward_shard(
        self,
        shard: Shard,
        request_id: str,
        prompt: str,
        activation: Optional[List[float]] = None,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> ShardExecutionResult:
        # Delegate activation framing until an RPC llama-server worker is attached.
        return await self._fallback.forward_shard(
            shard=shard,
            request_id=request_id,
            prompt=prompt,
            activation=activation,
            hop_trace=hop_trace,
        )

    async def stream_generate(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int = 128,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> AsyncIterator[str]:
        if self.has_python_bindings() and self.model_path:
            # Run llama-cpp-python in a worker thread to keep the event loop responsive.
            def _load_and_gen() -> List[str]:
                from llama_cpp import Llama  # type: ignore

                llm = Llama(model_path=self.model_path, n_gpu_layers=self.n_gpu_layers, verbose=False)
                out = llm(prompt, max_tokens=max_tokens, echo=False)
                text = out["choices"][0]["text"]
                return text.split(" ")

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
