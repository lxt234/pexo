"""Topology-aware model partitioning strategies (ring memory-weighted pipeline parallelism)."""

from __future__ import annotations

from typing import List, Optional

from .models import ModelCard
from .state import NodeInfo, Shard


class RingMemoryWeightedPartitioningStrategy:
    """Distributes model layers proportionally to each node's usable GPU/unified memory.

    Matches exo's default ring memory-weighted partitioning:
    - Nodes are ordered deterministically (descending usable memory, then node_id).
    - Every online node receives a contiguous layer range `[start_layer, end_layer)`.
    - Exact layer coverage is guaranteed: sum(shard.layer_count) == model.n_layers.
    """

    def partition(
        self,
        nodes: List[NodeInfo],
        model: ModelCard,
        quant: Optional[str] = None,
    ) -> List[Shard]:
        online = [n for n in nodes if n.status == "online"]
        if not online:
            return []

        ordered = sorted(
            online,
            key=lambda n: (-n.capabilities.usable_memory_bytes, n.node_id),
        )
        n_layers = model.n_layers
        total_model_mem = model.memory_bytes(quant)

        # If more nodes than layers exist, use the highest-memory subset.
        if len(ordered) > n_layers:
            ordered = ordered[:n_layers]

        weights = [max(1, n.capabilities.usable_memory_bytes) for n in ordered]
        total_weight = sum(weights)

        # Allocate at least 1 layer per participating node, distributing remainder by largest fractional part.
        raw = [n_layers * (w / total_weight) for w in weights]
        counts = [max(1, int(r)) for r in raw]
        diff = n_layers - sum(counts)

        if diff > 0:
            order = sorted(range(len(raw)), key=lambda i: raw[i] - int(raw[i]), reverse=True)
            for idx in range(diff):
                counts[order[idx % len(order)]] += 1
        elif diff < 0:
            order = sorted(range(len(counts)), key=lambda i: (counts[i], weights[i]), reverse=True)
            for _ in range(-diff):
                for i in order:
                    if counts[i] > 1:
                        counts[i] -= 1
                        break

        shards: List[Shard] = []
        cursor = 0
        for node, layer_count in zip(ordered, counts):
            start = cursor
            end = cursor + layer_count
            cursor = end
            est_mem = int(total_model_mem * (layer_count / n_layers))
            shards.append(
                Shard(
                    model_id=model.id,
                    start_layer=start,
                    end_layer=end,
                    n_layers=n_layers,
                    node_id=node.node_id,
                    backend=node.capabilities.preferred_backend,
                    estimated_memory_bytes=est_mem,
                )
            )
        return shards

    def can_fit(
        self,
        nodes: List[NodeInfo],
        model: ModelCard,
        quant: Optional[str] = None,
    ) -> bool:
        total_usable = sum(n.capabilities.usable_memory_bytes for n in nodes if n.status == "online")
        return total_usable >= model.memory_bytes(quant)
