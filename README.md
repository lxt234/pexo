# pexo

A lightweight, portable clone of [exo-explore/exo](https://github.com/exo-explore/exo) built for **Linux** and **Android**, with first-class detection and backend support for **Nvidia**, **AMD**, **Intel**, and mobile (**Adreno / Mali / Xclipse**) GPUs, plus decentralized **P2P clustering** and an **OpenAI-compatible API & web dashboard**.

## Key Features

- **Zero Required Python Dependencies** — Pure stdlib `asyncio` HTTP/1.1 + SSE server and UDP discovery, so it runs identically on desktop Linux and Android (Termux) with zero C-extension compile headaches.
- **Multi-Vendor GPU Detection & Backends** (`pexo/hardware.py`):
  - **Nvidia** — `nvidia-smi` (`cuda`, `vulkan`, `opencl`)
  - **AMD** — `rocm-smi` & `/sys/class/drm` (`rocm`, `vulkan`, `opencl`)
  - **Intel** — `/sys/class/drm` & `lspci` (`sycl`, `vulkan`, `opencl`)
  - **Android** — Termux / `getprop` / `vulkaninfo` for Adreno, Mali, and Xclipse GPUs with unified memory pooling
  - **Mixed-vendor auto-unification** — Automatically selects **Vulkan** when discrete GPUs from multiple vendors are present on one host
- **Decentralized P2P Clustering** (`pexo/discovery.py`, `pexo/state.py`):
  - Zero-config LAN auto-discovery via UDP broadcast (`52416`)
  - Static seed peers (`--peers host:port,...`) for hotspots, VPNs, or NAT
  - Event-sourced immutable cluster state (`apply_event`) with bully leader election
  - Heartbeat synchronization, RTT probing, and automatic dead-peer eviction
- **Topology-Aware Ring Partitioning** (`pexo/partitioning.py`):
  - Memory-weighted contiguous layer sharding (`RingMemoryWeightedPartitioningStrategy`)
  - Exact layer coverage across heterogeneous Linux GPUs and Android unified-memory devices
- **exo- & OpenAI-Compatible API + Built-in Dashboard** (`pexo/server.py`, `pexo/dashboard.py`):
  - Dashboard UI: `GET /`
  - OpenAI API: `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE & non-streaming), `POST /v1/completions`
  - Cluster API: `GET /health`, `GET /node_id`, `GET /state`, `GET /topology`, `GET /models`, `GET /models/instances`, `POST /models/place`, `DELETE /models/instances/{id}`
  - Internal P2P RPC: `POST /p2p/heartbeat`, `POST /p2p/event`, `POST /p2p/forward_shard`
- **Inference Engines** (`pexo/engine/`):
  - `LlamaCppEngine` — builds & integrates `llama-server` / `llama-cpp-python` across CUDA, ROCm, SYCL, Vulkan, OpenCL, and CPU
  - `SimulatedPipelineEngine` — deterministic zero-dependency shard executor so you can test and verify real multi-node ring activation forwarding out of the box

## Quick Start (Linux)

```bash
# Inspect detected Nvidia / AMD / Intel GPUs and usable VRAM
python3 -m pexo devices

# List catalog models and estimated memory footprints
python3 -m pexo models

# Preview memory-weighted layer shard placement
python3 -m pexo plan llama-3.1-8b

# Start node 1 (dashboard at http://localhost:52415/)
python3 -m pexo run --port 52415

# Start node 2 and join node 1 (UDP auto-discovers on LAN; --peers works anywhere)
python3 -m pexo run --port 52416 --peers 127.0.0.1:52415 --no-udp
```

## Quick Start (Android via Termux)

```bash
bash scripts/install-android.sh
python3 -m pexo run --port 52415 --peers <linux-node-ip>:52415
```

## Optional: Full GGUF Inference via llama.cpp

Pass `--model /path/to/model.gguf` to use `llama-server` or `llama-cpp-python`:

```bash
# Nvidia CUDA
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

# AMD ROCm/HIP
CMAKE_ARGS="-DGGML_HIP=on" pip install llama-cpp-python

# Intel / Cross-Vendor / Android Vulkan
CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python

python3 -m pexo run --model ./Llama-3.2-3B-Instruct-Q4_K_M.gguf --backend vulkan
```

## Real Multi-Node RPC Inference

`forward_shard` now uses llama.cpp's native RPC protocol instead of the simulated
16-dim activation pipeline. Each node runs a `rpc-server` worker; the coordinating
node runs `llama-server` with `--rpc <host:port>,...` built from pexo's shard ring,
and generates real tokens through the OpenAI-compatible API.

1. Build llama.cpp with RPC enabled on every machine (`cmake -B build -DGGML_RPC=ON`
   and build both `llama-server` and `rpc-server`), and put both binaries on `PATH`
   (or point `PEXO_RPC_SERVER` / `PEXO_LLAMA_SERVER` / `--rpc-server` at them).
2. Copy the **same GGUF model** to each node (or mount a shared path).
3. Start each node with `--model` and join them into one cluster:

```bash
# Node 1 (coordinator candidate, port 52415; rpc-server listens on 50052)
python3 -m pexo run --port 52415 --model /models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --backend cuda

# Node 2 (joins node 1; its rpc-server on 50052 is advertised automatically via heartbeats)
python3 -m pexo run --port 52415 --peers 192.168.1.10:52415 \
  --model /models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --backend vulkan
```

Useful flags / env vars:

| Option | Default | Purpose |
|---|---|---|
| `--rpc-port` / `PEXO_RPC_PORT` | `50052` | Port of this node's `rpc-server` worker |
| `--rpc-server` / `PEXO_RPC_SERVER` | `rpc-server` on `PATH` | Path to the `rpc-server` binary |
| `--llama-server-url` | auto-spawn | Attach to an already running `llama-server` |
| `--llama-port` | `8080` | Port of the local coordinating `llama-server` |
| `--no-auto-rpc` | off | Do not spawn a local `rpc-server` worker |

Verify real mode via `GET /health`: `"engine": "llamacpp-rpc"` and
`"rpc_endpoint": "<host>:<rpc_port>"`. The `pexo_trace` field in chat completions
lists the real RPC worker and layer range for each hop. If a peer becomes
unreachable mid-request, pexo raises an explicit error instead of fabricating
simulated activations. Without `--model` / llama.cpp binaries, the engine falls
back to `SimulatedPipelineEngine` for cluster-wiring tests.

## API Example

```bash
curl http://localhost:52415/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-3.1-8b",
    "messages": [{"role": "user", "content": "Hello from the cluster!"}]
  }'
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
