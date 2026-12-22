"""Base abstractions for pexo inference engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import AsyncIterator, Dict, List, Optional

from ..state import Shard


@dataclass
class ShardExecutionResult:
    """Activation packet passed between nodes in a pipeline-parallel ring."""

    request_id: str
    model_id: str
    shard_node_id: str
    backend: str
    start_layer: int
    end_layer: int
    activation: List[float]
    hop_trace: List[Dict[str, object]] = field(default_factory=list)
    output_text: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class InferenceEngine(ABC):
    """Abstract interface implemented by CUDA/ROCm/Vulkan/llama.cpp/sim engines."""

    name: str = "base"

    def __init__(self, backend: str = "cpu") -> None:
        self.backend = backend

    @abstractmethod
    async def forward_shard(
        self,
        shard: Shard,
        request_id: str,
        prompt: str,
        activation: Optional[List[float]] = None,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> ShardExecutionResult:
        """Execute layers `[shard.start_layer, shard.end_layer)` on this node."""

    @abstractmethod
    async def stream_generate(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int = 128,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> AsyncIterator[str]:
        """Yield generated text chunks after pipeline forward passes."""
