"""Functional fixtures: actual local HTTP, deterministic model responses."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
from types import SimpleNamespace

from PIL import Image
import pytest


@pytest.fixture
def ollama_service(monkeypatch):
    """An Ollama-shaped stub, not a real model or an inference quality test."""
    import localocr.ollama as module
    calls = []
    state = SimpleNamespace(fail_chat=False)
    metadata = dict(title="Local document study", author="Doe, Jane", year="2026",
                    journal="Test Journal")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, payload, status=200):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def do_GET(self):
            if self.path == "/api/version":
                self.respond({"version": "test-stub"})
            elif self.path == "/api/tags":
                self.respond({"models": [{"name": "qwen3-vl:8b"}]})
            elif self.path == "/api/ps":
                self.respond({"models": [{"name": "qwen3-vl:8b", "size": 6200000000,
                                          "size_vram": 0, "context_length": 8192}]})
            else:
                self.respond({"error": "unsupported path"}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            if self.path == "/api/show":
                self.respond({"capabilities": ["vision", "completion"],
                              "details": {"family": "test-stub", "quantization_level": "Q4_K_M"}})
                return
            if self.path != "/api/chat":
                self.respond({"error": "unsupported path"}, 404)
                return
            if state.fail_chat:
                self.respond({"error": "simulated inference failure"}, 500)
                return
            user = body["messages"][-1]
            for data in user.get("images", []):
                with Image.open(BytesIO(base64.b64decode(data, validate=True))) as image:
                    image.verify()
            if body.get("format"):
                content = json.dumps({key: metadata.get(key, "") for key in body["format"]["required"]})
            elif "Name the color" in user["content"]:
                content = "blue"
            elif user.get("images"):
                content = "[page 1] A plotted series rises. Small labels cannot be read reliably."
            else:
                content = "The document describes a local study [page 1]. The reported trend rises; verify chart values against the source."
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            # Split responses to exercise streamed assembly, including JSON metadata.
            cut = len(content) // 2
            for part, done in ((content[:cut], False), (content[cut:], True)):
                self.wfile.write(json.dumps({"message": {"content": part}, "done": done}).encode() + b"\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(module, "BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        yield SimpleNamespace(calls=calls, state=state)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
