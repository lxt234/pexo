"""Unit and integration tests for pexo."""

from __future__ import annotations

import asyncio
import json
import unittest
import urllib.request

from pexo.hardware import (
    GB,
    DeviceCapabilities,
    GpuDevice,
    _choose_preferred_backend,
    parse_nvidia_smi_output,
    parse_rocm_smi_json,
    parse_vulkaninfo_summary,
)
from pexo.models import get_model
from pexo.node import PexoNode
from pexo.partitioning import RingMemoryWeightedPartitioningStrategy
from pexo.server import PexoHTTPServer
from pexo.state import ClusterEvent, ClusterState, NodeInfo, apply_event


def _http_get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


class HardwareParsingTests(unittest.TestCase):
    def test_parse_nvidia_smi(self) -> None:
        raw = (
            "0, NVIDIA GeForce GTX 1060 6GB, 6144, 5900, 550.100, 0000:05:00.0, 6.1\n"
            "1, NVIDIA GeForce GTX 1050 Ti, 4096, 4000, 550.100, 0000:01:00.0, 6.1\n"
        )
        gpus = parse_nvidia_smi_output(raw)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].vendor, "nvidia")
        self.assertEqual(gpus[0].backend, "cuda")
        self.assertEqual(gpus[0].memory_total_bytes, 6144 * 1024 * 1024)
        self.assertEqual(gpus[1].pci_bus_id, "0000:01:00.0")

    def test_parse_rocm_smi_json(self) -> None:
        raw = json.dumps(
            {
                "card0": {
                    "Card Series": "AMD Radeon RX 7900 XTX",
                    "VRAM Total Memory (B)": str(24 * GB),
                    "VRAM Total Used Memory (B)": str(2 * GB),
                }
            }
        )
        gpus = parse_rocm_smi_json(raw)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].vendor, "amd")
        self.assertEqual(gpus[0].backend, "rocm")
        self.assertEqual(gpus[0].memory_free_bytes, 22 * GB)

    def test_parse_vulkaninfo_android_and_intel(self) -> None:
        raw = """
        deviceName        = Intel(R) UHD Graphics 770 (RPL-S)
        deviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName        = Adreno (TM) 740
        deviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
        deviceName        = llvmpipe (LLVM 18.1.0, 256 bits)
        deviceType        = PHYSICAL_DEVICE_TYPE_CPU
        """
        gpus = parse_vulkaninfo_summary(raw, fallback_mem_bytes=4 * GB)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].vendor, "intel")
        self.assertEqual(gpus[1].vendor, "qualcomm")
        self.assertEqual(gpus[1].backend, "vulkan")

    def test_mixed_vendor_selects_vulkan(self) -> None:
        nvidia = GpuDevice("n:0", "RTX 4070", "nvidia", "cuda", 12 * GB, 12 * GB)
        amd = GpuDevice("a:0", "RX 7800 XT", "amd", "rocm", 16 * GB, 16 * GB)
        self.assertEqual(_choose_preferred_backend([nvidia, amd]), "vulkan")
        self.assertEqual(_choose_preferred_backend([nvidia]), "cuda")

    def test_dedupe_gpus_normalizes_pci_domain(self) -> None:
        from pexo.hardware import _dedupe_gpus

        nv = [GpuDevice("nvidia:0", "NVIDIA GeForce GTX 1060 6GB", "nvidia", "cuda", 6 * GB, 6 * GB, pci_bus_id="00000000:05:00.0")]
        drm = [
            GpuDevice("nvidia:card2", "GP106 [GeForce GTX 1060 6GB]", "nvidia", "cuda", 6 * GB, 6 * GB, pci_bus_id="0000:05:00.0"),
            GpuDevice("intel:card1", "Intel UHD Graphics 770", "intel", "vulkan", 4 * GB, 4 * GB, pci_bus_id="0000:00:02.0", is_integrated=True),
        ]
        merged = _dedupe_gpus(nv, drm)
        self.assertEqual(len(merged), 2)
        self.assertEqual({g.vendor for g in merged}, {"nvidia", "intel"})


class PartitioningAndStateTests(unittest.TestCase):
    def _make_node(self, node_id: str, vram_gb: int, vendor: str, backend: str, is_android: bool = False) -> NodeInfo:
        gpu = GpuDevice(f"{vendor}:0", f"{vendor} GPU", vendor, backend, vram_gb * GB, vram_gb * GB, is_integrated=is_android)
        caps = DeviceCapabilities(
            hostname=node_id,
            os_name="android" if is_android else "linux",
            arch="aarch64" if is_android else "x86_64",
            model=node_id,
            cpu_count=8,
            ram_total_bytes=16 * GB,
            ram_available_bytes=12 * GB,
            gpus=[gpu],
            preferred_backend=backend,
            is_android=is_android,
            unified_memory=is_android,
        )
        return NodeInfo(node_id=node_id, host="127.0.0.1", port=52415, capabilities=caps)

    def test_ring_memory_weighted_partitioning_exact_coverage(self) -> None:
        nodes = [
            self._make_node("linux-nvidia", 12, "nvidia", "cuda"),
            self._make_node("linux-amd", 16, "amd", "rocm"),
            self._make_node("linux-intel", 4, "intel", "vulkan"),
            self._make_node("android-phone", 8, "qualcomm", "vulkan", is_android=True),
        ]
        model = get_model("llama-3.1-8b")
        assert model is not None
        shards = RingMemoryWeightedPartitioningStrategy().partition(nodes, model)
        self.assertEqual(len(shards), 4)
        self.assertEqual(sum(s.layer_count for s in shards), model.n_layers)
        self.assertTrue(shards[0].is_first_layer)
        self.assertTrue(shards[-1].is_last_layer)
        # Contiguous layers with zero gaps or overlaps
        for a, b in zip(shards, shards[1:]):
            self.assertEqual(a.end_layer, b.start_layer)
        # Largest VRAM node gets the most layers
        self.assertEqual(shards[0].node_id, "linux-amd")

    def test_event_sourced_state_and_leader_election(self) -> None:
        n1 = self._make_node("node-a", 8, "nvidia", "cuda")
        n2 = self._make_node("node-z", 8, "amd", "rocm")
        st = ClusterState()
        st = apply_event(st, ClusterEvent("node_joined", n1.to_dict(), "node-a", "e1"))
        self.assertEqual(st.leader_id, "node-a")
        st = apply_event(st, ClusterEvent("node_joined", n2.to_dict(), "node-z", "e2"))
        self.assertEqual(st.leader_id, "node-z")
        self.assertEqual(len(st.edges), 2)
        # Duplicate event ID is idempotent
        seq_before = st.seq
        st = apply_event(st, ClusterEvent("node_joined", n2.to_dict(), "node-z", "e2"))
        self.assertEqual(st.seq, seq_before)


class MultiNodeClusterIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_node_linux_android_cluster_and_ring_inference(self) -> None:
        linux_caps = DeviceCapabilities(
            hostname="linux-gpu",
            os_name="linux",
            arch="x86_64",
            model="Linux Desktop",
            cpu_count=12,
            ram_total_bytes=32 * GB,
            ram_available_bytes=24 * GB,
            gpus=[GpuDevice("nvidia:0", "GTX 1060 6GB", "nvidia", "cuda", 6 * GB, 6 * GB)],
            preferred_backend="cuda",
        )
        android_caps = DeviceCapabilities(
            hostname="android-phone",
            os_name="android",
            arch="aarch64",
            model="Pixel Android",
            cpu_count=8,
            ram_total_bytes=12 * GB,
            ram_available_bytes=8 * GB,
            gpus=[GpuDevice("vulkan:0", "Adreno 740", "qualcomm", "vulkan", 5 * GB, 5 * GB, is_integrated=True)],
            preferred_backend="vulkan",
            is_android=True,
            unified_memory=True,
        )

        node1 = PexoNode(
            host="127.0.0.1",
            port=0,
            node_id="linux-node-1",
            advertise_host="127.0.0.1",
            enable_udp=False,
            capabilities=linux_caps,
        )
        srv1 = PexoHTTPServer(node1)
        _, port1 = await srv1.start()
        node1.port = port1
        node1._register_self()

        node2 = PexoNode(
            host="127.0.0.1",
            port=0,
            node_id="android-node-2",
            advertise_host="127.0.0.1",
            static_peers=[("127.0.0.1", port1)],
            enable_udp=False,
            capabilities=android_caps,
        )
        srv2 = PexoHTTPServer(node2)
        _, port2 = await srv2.start()
        node2.port = port2
        node2._register_self()

        try:
            # Sync both ways so they form a 2-node cluster ring.
            await node2.sync_with_peers()
            await node1.sync_with_peers()

            state1 = await asyncio.to_thread(_http_get_json, f"http://127.0.0.1:{port1}/state")
            self.assertEqual(state1["online_node_count"], 2)
            self.assertIn("linux-node-1", state1["nodes"])
            self.assertIn("android-node-2", state1["nodes"])

            # Place a model on node1 and verify it replicates to node2.
            placed = await asyncio.to_thread(
                _http_post_json,
                f"http://127.0.0.1:{port1}/models/place",
                {"model_id": "llama-3.2-3b"},
            )
            self.assertEqual(len(placed["shards"]), 2)
            self.assertEqual(sum(s["layer_count"] for s in placed["shards"]), 28)

            # Run OpenAI-compatible chat completion across BOTH nodes in the ring.
            chat = await asyncio.to_thread(
                _http_post_json,
                f"http://127.0.0.1:{port1}/v1/chat/completions",
                {
                    "model": "llama-3.2-3b",
                    "messages": [{"role": "user", "content": "Hello Linux + Android cluster!"}],
                    "stream": False,
                },
            )
            trace = chat["pexo_trace"]
            self.assertEqual(len(trace), 2)
            self.assertEqual({h["node_id"] for h in trace}, {"linux-node-1", "android-node-2"})
            self.assertIn("pexo:llama-3.2-3b", chat["choices"][0]["message"]["content"])
            self.assertIn("2 shard(s)", chat["choices"][0]["message"]["content"])
        finally:
            await srv1.stop()
            await srv2.stop()


if __name__ == "__main__":
    unittest.main()
