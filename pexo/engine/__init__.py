"""Inference engine registry and auto-selection."""

from __future__ import annotations

from .base import InferenceEngine, ShardExecutionResult
from .distributed_sim import SimulatedPipelineEngine
from .llamacpp import LlamaCppEngine

__all__ = [
    "InferenceEngine",
    "ShardExecutionResult",
    "SimulatedPipelineEngine",
    "LlamaCppEngine",
    "create_engine",
]


def create_engine(
    backend: str,
    model_path: str | None = None,
    llama_server_path: str | None = None,
) -> InferenceEngine:
    """Select the best available inference engine for the node."""
    if model_path and (llama_server_path or LlamaCppEngine.has_python_bindings()):
        return LlamaCppEngine(backend=backend, model_path=model_path, binary_path=llama_server_path)
    return SimulatedPipelineEngine(backend=backend)
