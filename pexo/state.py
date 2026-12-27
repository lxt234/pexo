"""Event-sourced immutable cluster state for pexo (inspired by exo's state.py)."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .hardware import DeviceCapabilities


@dataclass
class NodeInfo:
    """A peer node participating in the pexo cluster."""

    node_id: str
    host: str
    port: int
    capabilities: DeviceCapabilities
    last_seen: float = field(default_factory=time.time)
    status: str = "online"  # online | degraded | offline
    rtt_ms: Optional[float] = None
    rpc_port: Optional[int] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "host": self.host,
            "port": self.port,
            "base_url": self.base_url,
            "capabilities": self.capabilities.to_dict(),
            "last_seen": self.last_seen,
            "status": self.status,
            "rtt_ms": self.rtt_ms,
            "rpc_port": self.rpc_port,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NodeInfo":
        return cls(
            node_id=str(data["node_id"]),
            host=str(data["host"]),
            port=int(data["port"]),
            capabilities=DeviceCapabilities.from_dict(data.get("capabilities", {})),
            last_seen=float(data.get("last_seen", time.time())),
            status=str(data.get("status", "online")),
            rtt_ms=data.get("rtt_ms"),
            rpc_port=int(data["rpc_port"]) if data.get("rpc_port") is not None else None,
        )


@dataclass(frozen=True)
class Shard:
    """A contiguous slice of model layers assigned to one node."""

    model_id: str
    start_layer: int
    end_layer: int  # exclusive
    n_layers: int
    node_id: str
    backend: str = "cpu"
    estimated_memory_bytes: int = 0

    @property
    def layer_count(self) -> int:
        return max(0, self.end_layer - self.start_layer)

    @property
    def is_first_layer(self) -> bool:
        return self.start_layer == 0

    @property
    def is_last_layer(self) -> bool:
        return self.end_layer >= self.n_layers

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layer_count"] = self.layer_count
        d["is_first_layer"] = self.is_first_layer
        d["is_last_layer"] = self.is_last_layer
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Shard":
        return cls(
            model_id=str(data["model_id"]),
            start_layer=int(data["start_layer"]),
            end_layer=int(data["end_layer"]),
            n_layers=int(data["n_layers"]),
            node_id=str(data["node_id"]),
            backend=str(data.get("backend", "cpu")),
            estimated_memory_bytes=int(data.get("estimated_memory_bytes", 0)),
        )


@dataclass
class ModelInstance:
    """A model placed across one or more cluster nodes as a ring of shards."""

    instance_id: str
    model_id: str
    quant: str
    shards: List[Shard]
    created_at: float = field(default_factory=time.time)
    status: str = "ready"  # loading | ready | error

    def to_dict(self) -> dict:
        return {
            "instance_id": self.instance_id,
            "model_id": self.model_id,
            "quant": self.quant,
            "shards": [s.to_dict() for s in self.shards],
            "created_at": self.created_at,
            "status": self.status,
            "ring_order": [s.node_id for s in self.shards],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelInstance":
        return cls(
            instance_id=str(data["instance_id"]),
            model_id=str(data["model_id"]),
            quant=str(data.get("quant", "q4_k_m")),
            shards=[Shard.from_dict(s) for s in data.get("shards", [])],
            created_at=float(data.get("created_at", time.time())),
            status=str(data.get("status", "ready")),
        )


@dataclass
class TopologyEdge:
    """Directed peer link in the cluster topology graph."""

    source: str
    target: str
    rtt_ms: Optional[float] = None
    transport: str = "http/lan"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClusterEvent:
    """An immutable event applied to ClusterState."""

    event_type: str  # node_joined | node_heartbeat | node_left | instance_placed | instance_removed
    payload: dict
    origin_node_id: str
    event_id: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ClusterEvent":
        return cls(
            event_type=str(data["event_type"]),
            payload=dict(data.get("payload", {})),
            origin_node_id=str(data.get("origin_node_id", "")),
            event_id=str(data.get("event_id", "")),
            timestamp=float(data.get("timestamp", time.time())),
        )


@dataclass
class ClusterState:
    """Replicated cluster state derived purely from ClusterEvent objects."""

    nodes: Dict[str, NodeInfo] = field(default_factory=dict)
    instances: Dict[str, ModelInstance] = field(default_factory=dict)
    edges: List[TopologyEdge] = field(default_factory=list)
    leader_id: Optional[str] = None
    seq: int = 0
    seen_event_ids: List[str] = field(default_factory=list)

    @property
    def total_usable_memory_bytes(self) -> int:
        return sum(
            n.capabilities.usable_memory_bytes
            for n in self.nodes.values()
            if n.status == "online"
        )

    @property
    def total_vram_bytes(self) -> int:
        return sum(
            n.capabilities.total_vram_bytes
            for n in self.nodes.values()
            if n.status == "online"
        )

    def online_nodes(self) -> List[NodeInfo]:
        return sorted(
            (n for n in self.nodes.values() if n.status == "online"),
            key=lambda n: (-n.capabilities.usable_memory_bytes, n.node_id),
        )

    def to_dict(self) -> dict:
        return {
            "leader_id": self.leader_id,
            "seq": self.seq,
            "node_count": len(self.nodes),
            "online_node_count": len(self.online_nodes()),
            "total_usable_memory_bytes": self.total_usable_memory_bytes,
            "total_vram_bytes": self.total_vram_bytes,
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "instances": {iid: inst.to_dict() for iid, inst in self.instances.items()},
            "topology": {
                "nodes": [n.node_id for n in self.online_nodes()],
                "edges": [e.to_dict() for e in self.edges],
            },
        }


def elect_leader(nodes: Dict[str, NodeInfo]) -> Optional[str]:
    """Deterministic bully-style leader election: highest node_id among online nodes."""
    online = [nid for nid, n in nodes.items() if n.status == "online"]
    if not online:
        return None
    return max(online)


def _rebuild_ring_edges(nodes: Dict[str, NodeInfo]) -> List[TopologyEdge]:
    online = sorted(
        (n for n in nodes.values() if n.status == "online"),
        key=lambda n: (-n.capabilities.usable_memory_bytes, n.node_id),
    )
    if len(online) < 2:
        return []
    edges: List[TopologyEdge] = []
    for i, src in enumerate(online):
        dst = online[(i + 1) % len(online)]
        transport = "android/lan" if (src.capabilities.is_android or dst.capabilities.is_android) else "http/lan"
        edges.append(
            TopologyEdge(
                source=src.node_id,
                target=dst.node_id,
                rtt_ms=dst.rtt_ms,
                transport=transport,
            )
        )
    return edges


def apply_event(state: ClusterState, event: ClusterEvent) -> ClusterState:
    """Pure reducer: returns a new ClusterState with `event` applied."""
    if event.event_id and event.event_id in state.seen_event_ids:
        return state

    new_nodes = {nid: copy.deepcopy(n) for nid, n in state.nodes.items()}
    new_instances = {iid: copy.deepcopy(inst) for iid, inst in state.instances.items()}
    new_seen = (state.seen_event_ids + ([event.event_id] if event.event_id else []))[-512:]

    etype = event.event_type
    payload = event.payload

    if etype in ("node_joined", "node_heartbeat"):
        info = NodeInfo.from_dict(payload)
        info.last_seen = max(info.last_seen, event.timestamp)
        info.status = "online"
        if info.node_id in new_nodes and info.rtt_ms is None:
            info.rtt_ms = new_nodes[info.node_id].rtt_ms
        new_nodes[info.node_id] = info
    elif etype == "node_left":
        nid = str(payload.get("node_id", ""))
        new_nodes.pop(nid, None)
    elif etype == "instance_placed":
        inst = ModelInstance.from_dict(payload)
        new_instances[inst.instance_id] = inst
    elif etype == "instance_removed":
        iid = str(payload.get("instance_id", ""))
        new_instances.pop(iid, None)

    return ClusterState(
        nodes=new_nodes,
        instances=new_instances,
        edges=_rebuild_ring_edges(new_nodes),
        leader_id=elect_leader(new_nodes),
        seq=state.seq + 1,
        seen_event_ids=new_seen,
    )
