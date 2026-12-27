"""Tests for real llama.cpp RPC inference wiring (no GPU/toolkit required)."""

from __future__ import annotations

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pexo.engine.llamacpp import LlamaCppEngine
from pexo.engine.rpc_runtime import LlamaServerClient, LlamaServerProcess, RpcWorkerProcess
from pexo.hardware import GB, DeviceCapabilities, GpuDevice
from pexo.node import PexoNode
from pexo.server import PexoHTTPServer
from pexo.state import Shard

STUB_REPLY = "HELLO FROM REAL LLAMA RPC STREAM"


class _StubLlamaHandler(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, fmt, *args):  # silence test noise
        pass

    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        type(self).requests.append({"path": self.path, "body": body})
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for idx, word in enumerate(STUB_REPLY.split(" ")):
                chunk = {
                    "id": "cmpl-stub",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": ("" if idx == 0 else " ") + word}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        payload = {
            "id": "cmpl-stub",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": STUB_REPLY}}],
        }
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class _StubServer:
    def __init__(self):
        _StubLlamaHandler.requests = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _StubLlamaHandler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)


class RpcRuntimeCommandTests(unittest.TestCase):
    def test_rpc_worker_command(self):
        worker = RpcWorkerProcess(port=50099, host="0.0.0.0", binary_path="/opt/llama/rpc-server")
        self.assertEqual(
            worker.build_command(),
            ["/opt/llama/rpc-server", "-H", "0.0.0.0", "-p", "50099"],
        )

    def test_llama_server_command_includes_rpc_peers(self):
        proc = LlamaServerProcess(
            model_path="/models/qwen.gguf",
            binary_path="/opt/llama/llama-server",
            port=8080,
        )
        cmd = proc.build_command(["192.168.1.10:50052", "192.168.1.11:50053"])
        self.assertEqual(
            cmd,
            [
                "/opt/llama/llama-server",
                "-m", "/models/qwen.gguf",
                "--host", "127.0.0.1",
                "--port", "8080",
                "-ngl", "-1",
                "--rpc", "192.168.1.10:50052,192.168.1.11:50053",
            ],
        )

    def test_llama_server_command_without_peers(self):
        proc = LlamaServerProcess(model_path="m.gguf", binary_path="llama-server", port=8081)
        self.assertNotIn("--rpc", proc.build_command([]))


class RealRpcEngineTests(unittest.IsolatedAsyncioTestCase):
    async def test_forward_shard_uses_real_llama_server(self):
        with _StubServer() as stub:
            engine = LlamaCppEngine(
                backend="vulkan",
                model_path="fake.gguf",
                server_url=stub.base_url,
                auto_start_rpc=False,
            )
            self.assertTrue(engine.is_real_rpc)
            shard = Shard("llama-3.2-3b", 14, 28, 28, "node-b")
            result = await engine.forward_shard(shard, "req-1", "hi")
            self.assertEqual(result.engine if hasattr(result, "engine") else result.hop_trace[0]["engine"], "llamacpp-rpc")
            self.assertEqual(result.activation, [])
            self.assertIsNone(result.output_text)
            self.assertEqual(result.hop_trace[0]["layers"], "14-27")
            self.assertEqual(result.hop_trace[0]["engine"], "llamacpp-rpc")
            self.assertEqual(_StubLlamaHandler.requests, [])

    async def test_stream_generate_yields_real_tokens(self):
        with _StubServer() as stub:
            engine = LlamaCppEngine(model_path="fake.gguf", server_url=stub.base_url, auto_start_rpc=False)
            chunks = [c async for c in engine.stream_generate("hi", "llama-3.2-3b")]
            self.assertEqual("".join(chunks), STUB_REPLY)
            self.assertNotIn("[pexo:", "".join(chunks))

    async def test_client_stream_parses_sse(self):
        with _StubServer() as stub:
            self.assertTrue(LlamaServerClient.is_healthy(stub.base_url))
            parts = list(LlamaServerClient.chat_completion_stream(stub.base_url, "hi"))
            self.assertEqual("".join(parts), STUB_REPLY)


class TwoNodeRealRpcClusterTests(unittest.IsolatedAsyncioTestCase):
    def _caps(self, node_id: str, backend: str, vendor: str) -> DeviceCapabilities:
        return DeviceCapabilities(
            hostname=node_id,
            os_name="linux",
            arch="x86_64",
            model=node_id,
            cpu_count=8,
            ram_total_bytes=32 * GB,
            ram_available_bytes=24 * GB,
            gpus=[GpuDevice(f"{vendor}:0", f"{vendor} GPU", vendor, backend, 8 * GB, 8 * GB)],
            preferred_backend=backend,
        )

    async def test_chat_completion_runs_over_real_rpc_endpoints(self):
        with _StubServer() as stub:
            node1 = PexoNode(
                host="127.0.0.1", port=0, node_id="rpc-node-1",
                advertise_host="127.0.0.1", enable_udp=False,
                capabilities=self._caps("rpc-node-1", "cuda", "nvidia"),
                rpc_port=50101, auto_start_rpc=False,
            )
            srv1 = PexoHTTPServer(node1)
            await srv1.start()
            node1.port = srv1._server.sockets[0].getsockname()[1]
            node1.engine = LlamaCppEngine(
                backend="cuda", model_path="fake.gguf", server_url=stub.base_url,
                rpc_port=50101, rpc_advertise_host="127.0.0.1",
                rpc_server_path="/opt/llama/rpc-server", auto_start_rpc=False,
            )
            node1._register_self()

            node2 = PexoNode(
                host="127.0.0.1", port=0, node_id="rpc-node-2",
                advertise_host="127.0.0.1",
                static_peers=[("127.0.0.1", node1.port)],
                enable_udp=False,
                capabilities=self._caps("rpc-node-2", "vulkan", "amd"),
                rpc_port=50102, auto_start_rpc=False,
            )
            srv2 = PexoHTTPServer(node2)
            await srv2.start()
            node2.port = srv2._server.sockets[0].getsockname()[1]
            node2.engine = LlamaCppEngine(
                backend="vulkan", model_path="fake.gguf", server_url=stub.base_url,
                rpc_port=50102, rpc_advertise_host="127.0.0.1",
                rpc_server_path="/opt/llama/rpc-server", auto_start_rpc=False,
            )
            node2._register_self()

            try:
                await node2.sync_with_peers()
                await node1.sync_with_peers()
                self.assertEqual(len(node1.state.online_nodes()), 2)

                placed = await asyncio.to_thread(
                    _post_json,
                    f"http://127.0.0.1:{node1.port}/models/place",
                    {"model_id": "llama-3.2-3b"},
                )
                self.assertEqual(len(placed["shards"]), 2)

                chat = await asyncio.to_thread(
                    _post_json,
                    f"http://127.0.0.1:{node1.port}/v1/chat/completions",
                    {
                        "model": "llama-3.2-3b",
                        "messages": [{"role": "user", "content": "Hello RPC cluster"}],
                        "stream": False,
                    },
                )
                content = chat["choices"][0]["message"]["content"]
                self.assertEqual(content, " ".join(STUB_REPLY.split(" ")))
                self.assertNotIn("[pexo:", content)
                trace = chat["pexo_trace"]
                self.assertEqual(len(trace), 2)
                self.assertEqual({h["node_id"] for h in trace}, {"rpc-node-1", "rpc-node-2"})
                self.assertEqual({h["rpc_endpoint"] for h in trace}, {"127.0.0.1:50101", "127.0.0.1:50102"})
                self.assertTrue(all(h["engine"] == "llamacpp-rpc" for h in trace))
                self.assertIn("127.0.0.1:50102", node1.engine.rpc_peers)
                # Real inference must run exactly once (no duplicate forward_shard generation).
                self.assertEqual(len(_StubLlamaHandler.requests), 1)
            finally:
                await srv1.stop()
                await srv2.stop()

    async def test_unreachable_peer_raises_instead_of_fabricating(self):
        with _StubServer() as stub:
            node = PexoNode(
                host="127.0.0.1", port=0, node_id="solo-rpc",
                advertise_host="127.0.0.1", enable_udp=False,
                capabilities=self._caps("solo-rpc", "cuda", "nvidia"),
                rpc_port=50103, auto_start_rpc=False,
            )
            node.engine = LlamaCppEngine(
                backend="cuda", model_path="fake.gguf", server_url=stub.base_url,
                auto_start_rpc=False,
            )
            # Inject an online peer that is not listening on its HTTP port.
            from pexo.state import ClusterEvent

            ghost = self._caps("ghost-rpc", "vulkan", "amd")
            ev = ClusterEvent(
                event_type="node_joined",
                payload={
                    "node_id": "ghost-rpc", "host": "127.0.0.1", "port": 59999,
                    "capabilities": ghost.to_dict(), "status": "online", "rpc_port": 50199,
                },
                origin_node_id="ghost-rpc", event_id="ghost-ev",
            )
            await node.apply_remote_event(ev)
            with self.assertRaises(RuntimeError):
                await node.execute_pipeline("llama-3.2-3b", "hi")


def _post_json(url: str, payload: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
