"""Command-line interface for pexo."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from typing import List, Optional

from . import __version__
from .discovery import parse_peer_list
from .engine.rpc_runtime import default_rpc_port, find_rpc_server_binary
from .hardware import format_bytes, probe_device_capabilities
from .models import get_model, list_models
from .node import PexoNode
from .partitioning import RingMemoryWeightedPartitioningStrategy
from .server import PexoHTTPServer
from .state import NodeInfo


def _cmd_devices(args: argparse.Namespace) -> int:
    caps = probe_device_capabilities(forced_backend=args.backend)
    if args.json:
        print(json.dumps(caps.to_dict(), indent=2))
        return 0

    print(f"Host:              {caps.hostname} ({caps.os_name}/{caps.arch})")
    print(f"Android/Termux:    {'yes' if caps.is_android else 'no'}")
    print(f"CPU Cores:         {caps.cpu_count}")
    print(f"System RAM:        {format_bytes(caps.ram_available_bytes)} free / {format_bytes(caps.ram_total_bytes)} total")
    print(f"Preferred Backend: {caps.preferred_backend}")
    print(f"Usable Memory:     {format_bytes(caps.usable_memory_bytes)}")
    print(f"llama-server:      {caps.llama_server_path or 'not found (using simulated-pipeline fallback)'}")
    rpc_bin = find_rpc_server_binary()
    print(f"rpc-server:        {rpc_bin or 'not found (remote layer offload disabled)'} (port {default_rpc_port()})")
    print("")
    if not caps.gpus:
        print("Detected GPUs: none (using CPU fallback)")
        return 0

    print(f"Detected GPUs ({len(caps.gpus)}):")
    for g in caps.gpus:
        tag = "iGPU" if g.is_integrated else "dGPU"
        mem = format_bytes(g.memory_total_bytes)
        free = format_bytes(g.memory_free_bytes)
        backends = ", ".join(g.supported_backends) or g.backend
        print(f"  - [{g.vendor.upper()} {tag}] {g.name}")
        print(f"      ID: {g.id} | VRAM: {free} free / {mem} total | Backends: {backends}")
        if g.pci_bus_id or g.driver:
            print(f"      PCI: {g.pci_bus_id or '-'} | Driver: {g.driver or '-'}")
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    models = list_models()
    if args.json:
        print(json.dumps([m.to_dict() for m in models], indent=2))
        return 0
    print(f"{'MODEL ID':<26} {'LAYERS':>6} {'PARAMS':>7} {'EST MEM (Q4_K_M)':>17}  DESCRIPTION")
    for m in models:
        print(
            f"{m.id:<26} {m.n_layers:>6} {m.parameters_b:>6.1f}B "
            f"{format_bytes(m.memory_bytes()):>17}  {m.description}"
        )
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    card = get_model(args.model_id)
    if not card:
        print(f"Unknown model: {args.model_id}. Run `pexo models` to list available models.", file=sys.stderr)
        return 1
    caps = probe_device_capabilities(forced_backend=args.backend)
    local = NodeInfo(node_id=f"{caps.hostname}-local", host="127.0.0.1", port=52415, capabilities=caps)
    strat = RingMemoryWeightedPartitioningStrategy()
    shards = strat.partition([local], card, args.quant)
    fits = strat.can_fit([local], card, args.quant)
    print(f"Model: {card.id} ({card.n_layers} layers, ~{format_bytes(card.memory_bytes(args.quant))})")
    print(f"Fits on single local node: {'YES' if fits else 'NO — cluster more Linux/Android nodes!'}")
    for s in shards:
        print(
            f"  - {s.node_id}: layers {s.start_layer}-{s.end_layer - 1} "
            f"({s.layer_count} layers, backend={s.backend}, ~{format_bytes(s.estimated_memory_bytes)})"
        )
    return 0


async def _run_node(args: argparse.Namespace) -> int:
    peers = parse_peer_list(args.peers)
    node = PexoNode(
        host=args.host,
        port=args.port,
        node_id=args.node_id,
        advertise_host=args.advertise_host,
        static_peers=peers,
        backend=args.backend,
        model_path=args.model,
        enable_udp=not args.no_udp,
        rpc_port=args.rpc_port,
        rpc_server_path=args.rpc_server,
        llama_server_url=args.llama_server_url,
        auto_start_rpc=not args.no_auto_rpc,
        llama_port=args.llama_port,
    )
    server = PexoHTTPServer(node)
    await server.start()
    await node.start()

    print(f"pexo v{__version__} node started")
    print(f"  Node ID:   {node.node_id}")
    print(f"  Platform:  {node.capabilities.os_name}/{node.capabilities.arch} ({node.capabilities.preferred_backend})")
    print(f"  Hardware:  {node.capabilities.chip_summary} | Usable: {format_bytes(node.capabilities.usable_memory_bytes)}")
    print(f"  Dashboard: http://{node.advertise_host}:{node.port}/")
    print(f"  API Base:  http://{node.advertise_host}:{node.port}/v1")
    print(f"  Engine:    {'llamacpp-rpc' if node.is_real_rpc else 'simulated-pipeline'}")
    if node.rpc_endpoint:
        print(f"  RPC:       {node.rpc_endpoint}")
    if peers:
        print(f"  Peers:     {', '.join(f'{h}:{p}' for h, p in peers)}")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await stop_event.wait()
    finally:
        await node.stop()
        await server.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pexo",
        description="Portable exo clone for Linux & Android with Nvidia, AMD, Intel GPU support and P2P clustering.",
    )
    parser.add_argument("--version", action="version", version=f"pexo {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="Detect local GPUs (Nvidia/AMD/Intel/Android) and memory")
    p_dev.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "sycl", "vulkan", "opencl", "cpu"])
    p_dev.add_argument("--json", action="store_true")
    p_dev.set_defaults(func=_cmd_devices)

    p_mod = sub.add_parser("models", help="List built-in model registry and memory requirements")
    p_mod.add_argument("--json", action="store_true")
    p_mod.set_defaults(func=_cmd_models)

    p_plan = sub.add_parser("plan", help="Preview memory-weighted layer shard placement")
    p_plan.add_argument("model_id")
    p_plan.add_argument("--quant", default=None)
    p_plan.add_argument("--backend", default="auto")
    p_plan.set_defaults(func=_cmd_plan)

    p_run = sub.add_parser("run", help="Start a pexo cluster node, dashboard, and OpenAI-compatible API")
    p_run.add_argument("--host", default="0.0.0.0")
    p_run.add_argument("--port", type=int, default=52415)
    p_run.add_argument("--node-id", default=None)
    p_run.add_argument("--advertise-host", default=None)
    p_run.add_argument("--peers", default=None, help="Comma-separated seed peers (e.g. 192.168.1.10:52415,192.168.1.11:52415)")
    p_run.add_argument("--backend", default="auto", choices=["auto", "cuda", "rocm", "sycl", "vulkan", "opencl", "cpu"])
    p_run.add_argument("--model", default=None, help="Path to a GGUF model; enables real llama.cpp RPC inference")
    p_run.add_argument("--rpc-port", type=int, default=None, help="Port for local rpc-server worker (default: PEXO_RPC_PORT or 50052)")
    p_run.add_argument("--rpc-server", default=None, help="Path to the rpc-server binary")
    p_run.add_argument("--llama-server-url", default=None, help="Use an already running llama-server at this base URL")
    p_run.add_argument("--llama-port", type=int, default=8080, help="Port for the local coordinating llama-server")
    p_run.add_argument("--no-auto-rpc", action="store_true", help="Do not spawn a local rpc-server worker")
    p_run.add_argument("--no-udp", action="store_true", help="Disable LAN UDP broadcast discovery")
    p_run.add_argument("--debug", action="store_true")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        logging.basicConfig(
            level=logging.DEBUG if args.debug else logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        return asyncio.run(_run_node(args))
    return int(args.func(args))
