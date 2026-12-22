"""Pure-Python distributed pipeline shard executor (zero external dependencies).

Executes real deterministic floating-point transforms across each node's assigned
layer range `[start_layer, end_layer)` so multi-node ring clustering, hop tracing,
and streaming SSE completions can be exercised end-to-end on Linux and Android
even before a GGUF model or GPU toolkit is installed.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from typing import AsyncIterator, Dict, List, Optional

from ..state import Shard
from .base import InferenceEngine, ShardExecutionResult

ACTIVATION_DIM = 16


def _embed_prompt(prompt: str, dim: int = ACTIVATION_DIM) -> List[float]:
    digest = hashlib.sha256(prompt.encode("utf-8", errors="ignore")).digest()
    return [round((digest[i % len(digest)] / 255.0) * 2.0 - 1.0, 5) for i in range(dim)]


def _apply_layer_block(vec: List[float], layer_idx: int) -> List[float]:
    """Lightweight deterministic residual transform representing one transformer layer."""
    n = len(vec)
    out: List[float] = []
    phase = (layer_idx + 1) * 0.173
    for i in range(n):
        prev = vec[(i - 1) % n]
        nxt = vec[(i + 1) % n]
        mixed = vec[i] * 0.65 + prev * 0.2 + nxt * 0.15 + math.sin(phase + i) * 0.05
        out.append(round(math.tanh(mixed), 6))
    return out


class SimulatedPipelineEngine(InferenceEngine):
    """Zero-dependency pipeline engine for testing & running pexo clusters out of the box."""

    name = "simulated-pipeline"

    def __init__(self, backend: str = "cpu") -> None:
        super().__init__(backend=backend)

    async def forward_shard(
        self,
        shard: Shard,
        request_id: str,
        prompt: str,
        activation: Optional[List[float]] = None,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> ShardExecutionResult:
        t0 = time.perf_counter()
        vec = list(activation) if activation else _embed_prompt(prompt)
        for layer_idx in range(shard.start_layer, shard.end_layer):
            vec = _apply_layer_block(vec, layer_idx)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        trace = list(hop_trace or [])
        trace.append(
            {
                "node_id": shard.node_id,
                "backend": self.backend,
                "layers": f"{shard.start_layer}-{shard.end_layer - 1}",
                "layer_count": shard.layer_count,
                "elapsed_ms": elapsed_ms,
            }
        )
        return ShardExecutionResult(
            request_id=request_id,
            model_id=shard.model_id,
            shard_node_id=shard.node_id,
            backend=self.backend,
            start_layer=shard.start_layer,
            end_layer=shard.end_layer,
            activation=vec,
            hop_trace=trace,
        )

    async def stream_generate(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int = 128,
        hop_trace: Optional[List[Dict[str, object]]] = None,
    ) -> AsyncIterator[str]:
        trace = hop_trace or []
        hops = len(trace)
        route = " -> ".join(f"{h['node_id']}[{h['backend']}:{h['layers']}]" for h in trace) or "local"
        response = (
            f"[pexo:{model_id} | {hops} shard(s) | pipeline {route}] "
            f"Processed prompt ({len(prompt)} chars) across the distributed ring. "
            f"Attach a GGUF model via `--model /path/to/model.gguf` to run full llama.cpp "
            f"inference on Nvidia CUDA, AMD ROCm, Intel SYCL, or Vulkan/Android GPUs."
        )
        words = response.split(" ")[: max(1, max_tokens)]
        for idx, word in enumerate(words):
            yield ("" if idx == 0 else " ") + word
            await asyncio.sleep(0.01)
