"""Zero-dependency asyncio HTTP/1.1 + SSE server exposing exo- and OpenAI-compatible APIs."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

from .dashboard import DASHBOARD_HTML
from .node import PexoNode
from .state import ClusterEvent, Shard

logger = logging.getLogger("pexo.server")

REASON_PHRASES = {
    200: "OK",
    201: "Created",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}


class PexoHTTPServer:
    """Async HTTP/1.1 server built purely on stdlib `asyncio` (works on Linux & Android)."""

    def __init__(self, node: PexoNode) -> None:
        self.node = node
        self._server: Optional[asyncio.Server] = None

    async def start(self) -> Tuple[str, int]:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.node.bind_host,
            port=self.node.port,
        )
        sock = self._server.sockets[0]
        host, port = sock.getsockname()[:2]
        return str(host), int(port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, headers, body = await self._read_request(reader)
            if not method:
                return
            await self._dispatch(method, path, headers, body, writer)
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:
            logger.exception("Unhandled HTTP error: %s", exc)
            try:
                await self._send_json(writer, 500, {"error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _read_request(
        self, reader: asyncio.StreamReader
    ) -> Tuple[str, str, Dict[str, str], bytes]:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=15.0)
        head_text = raw_head.decode("iso-8859-1", errors="replace")
        lines = head_text.split("\r\n")
        if not lines or " " not in lines[0]:
            return "", "", {}, b""
        parts = lines[0].split(" ", 2)
        method = parts[0].upper()
        target = parts[1]
        path = urlparse(target).path or "/"
        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        content_length = int(headers.get("content-length", "0") or 0)
        body = b""
        if content_length > 0:
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=30.0)
        return method, path, headers, body

    async def _send_bytes(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        content_type: str,
        payload: bytes,
    ) -> None:
        reason = REASON_PHRASES.get(status, "OK")
        header = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            f"Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8")
        writer.write(header + payload)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, data: dict) -> None:
        await self._send_bytes(writer, status, "application/json", json.dumps(data).encode("utf-8"))

    async def _dispatch(
        self,
        method: str,
        path: str,
        headers: Dict[str, str],
        body: bytes,
        writer: asyncio.StreamWriter,
    ) -> None:
        if method == "OPTIONS":
            await self._send_bytes(writer, 204, "text/plain", b"")
            return

        if method == "GET" and path == "/":
            await self._send_bytes(writer, 200, "text/html; charset=utf-8", DASHBOARD_HTML.encode("utf-8"))
            return

        if method == "GET" and path == "/health":
            await self._send_json(
                writer,
                200,
                {
                    "status": "ok",
                    "node_id": self.node.node_id,
                    "backend": self.node.capabilities.preferred_backend,
                    "os": self.node.capabilities.os_name,
                    "engine": "llamacpp-rpc" if self.node.is_real_rpc else "simulated-pipeline",
                    "rpc_endpoint": self.node.rpc_endpoint,
                },
            )
            return

        if method == "GET" and path == "/node_id":
            await self._send_json(writer, 200, {"node_id": self.node.node_id})
            return

        if method == "GET" and path == "/state":
            await self._send_json(writer, 200, self.node.state.to_dict())
            return

        if method == "GET" and path == "/topology":
            await self._send_json(writer, 200, self.node.state.to_dict()["topology"])
            return

        if method == "GET" and path == "/models":
            await self._send_json(writer, 200, {"models": self.node.models_payload()})
            return

        if method == "GET" and path == "/models/instances":
            await self._send_json(
                writer,
                200,
                {"instances": [i.to_dict() for i in self.node.state.instances.values()]},
            )
            return

        if method == "POST" and path == "/models/place":
            data = self._parse_json(body)
            model_id = str(data.get("model_id", "llama-3.2-3b"))
            quant = data.get("quant")
            inst = await self.node.place_model(model_id=model_id, quant=str(quant) if quant else None)
            await self._send_json(writer, 201, inst.to_dict())
            return

        if method == "DELETE" and path.startswith("/models/instances/"):
            iid = path.split("/models/instances/", 1)[1].strip("/")
            removed = await self.node.remove_instance(iid)
            if not removed:
                await self._send_json(writer, 404, {"error": f"Instance {iid} not found"})
                return
            await self._send_json(writer, 200, {"deleted": iid})
            return

        # OpenAI-compatible endpoints
        if method == "GET" and path == "/v1/models":
            now = int(time.time())
            items = [
                {
                    "id": m["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": "pexo-cluster",
                    "n_layers": m["n_layers"],
                    "estimated_memory_bytes": m["estimated_memory_bytes"],
                }
                for m in self.node.models_payload()
            ]
            await self._send_json(writer, 200, {"object": "list", "data": items})
            return

        if method == "POST" and path == "/v1/chat/completions":
            await self._handle_chat_completions(body, writer)
            return

        if method == "POST" and path == "/v1/completions":
            data = self._parse_json(body)
            prompt = str(data.get("prompt", ""))
            data["messages"] = [{"role": "user", "content": prompt}]
            await self._handle_chat_completions(json.dumps(data).encode("utf-8"), writer)
            return

        # Internal P2P cluster endpoints
        if method == "POST" and path == "/p2p/heartbeat":
            resp = await self.node.handle_heartbeat(self._parse_json(body))
            await self._send_json(writer, 200, resp)
            return

        if method == "POST" and path == "/p2p/event":
            ev = ClusterEvent.from_dict(self._parse_json(body))
            changed = await self.node.apply_remote_event(ev)
            await self._send_json(writer, 200, {"applied": changed, "seq": self.node.state.seq})
            return

        if method == "POST" and path == "/p2p/forward_shard":
            data = self._parse_json(body)
            shard = Shard.from_dict(data["shard"])
            result = await self.node.engine.forward_shard(
                shard=shard,
                request_id=str(data.get("request_id", uuid.uuid4().hex)),
                prompt=str(data.get("prompt", "")),
                activation=data.get("activation"),
                hop_trace=data.get("hop_trace"),
            )
            payload = result.to_dict()
            payload["rpc_endpoint"] = self.node.rpc_endpoint
            await self._send_json(writer, 200, payload)
            return

        await self._send_json(writer, 404, {"error": f"Unknown route: {method} {path}"})

    async def _handle_chat_completions(self, body: bytes, writer: asyncio.StreamWriter) -> None:
        data = self._parse_json(body)
        model_id = str(data.get("model", "llama-3.2-3b"))
        messages = data.get("messages", [])
        if not isinstance(messages, list):
            await self._send_json(writer, 400, {"error": "`messages` must be a list"})
            return
        max_tokens = int(data.get("max_tokens", 128) or 128)
        stream = bool(data.get("stream", False))

        result, gen = await self.node.stream_chat(model_id=model_id, messages=messages, max_tokens=max_tokens)
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        if stream:
            sse_headers = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n"
            ).encode("utf-8")
            writer.write(sse_headers)
            await writer.drain()
            async for chunk in gen:
                event = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                }
                writer.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                await writer.drain()
            end_event = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "pexo_trace": result.hop_trace,
            }
            writer.write(f"data: {json.dumps(end_event)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            await writer.drain()
            return

        parts = []
        async for chunk in gen:
            parts.append(chunk)
        content = "".join(parts)
        await self._send_json(
            writer,
            200,
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": sum(len(str(m.get("content", "")).split()) for m in messages),
                    "completion_tokens": len(content.split()),
                    "total_tokens": sum(len(str(m.get("content", "")).split()) for m in messages) + len(content.split()),
                },
                "pexo_trace": result.hop_trace,
            },
        )

    @staticmethod
    def _parse_json(body: bytes) -> dict:
        if not body:
            return {}
        try:
            obj = json.loads(body.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
