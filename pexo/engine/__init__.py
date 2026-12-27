"""Inference engine registry and auto-selection."""

from __future__ import annotations

from typing import List, Optional

from .base import InferenceEngine, ShardExecutionResult
from .distributed_sim import SimulatedPipelineEngine
from .llamacpp import LlamaCppEngine
from .rpc_runtime import DEFAULT_LLAMA_PORT, RpcWorkerProcess, LlamaServerProcess, LlamaServerClient

__all__ = [
    "InferenceEngine",
    "ShardExecutionResult",
    "SimulatedPipelineEngine",
    "LlamaCppEngine",
    "RpcWorkerProcess",
    "LlamaServerProcess",
    "LlamaServerClient",
    "create_engine",
]


def create_engine(
    backend: str,
    model_path: str | None = None,
    llama_server_path: str | None = None,
    rpc_port: int | None = None,
    rpc_server_path: str | None = None,
    rpc_peers: List[str] | None = None,
    server_url: str | None = None,
    auto_start_rpc: bool = True,
    rpc_advertise_host: str = "127.0.0.1",
    llama_port: int = DEFAULT_LLAMA_PORT,
) -> InferenceEngine:
    """Select the best available inference engine for the node."""
    if model_path and (llama_server_path or server_url or LlamaCppEngine.has_python_bindings()):
        return LlamaCppEngine(
            backend=backend,
            model_path=model_path,
            binary_path=llama_server_path,
            rpc_port=rpc_port,
            rpc_server_path=rpc_server_path,
            rpc_peers=rpc_peers,
            server_url=server_url,
            auto_start_rpc=auto_start_rpc,
            rpc_advertise_host=rpc_advertise_host,
            llama_port=llama_port,
        )
    return SimulatedPipelineEngine(backend=backend)
