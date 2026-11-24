import json
import threading

import pytest

from localocr.ollama import Cancelled, Client


class Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_lines(self):
        return (json.dumps(row).encode() for row in self.data)


def test_stream_error_is_not_success(monkeypatch):
    client = Client()
    monkeypatch.setattr(client.http, "post", lambda *a, **kw: Response([{"error": "out of memory"}]))
    with pytest.raises(RuntimeError, match="out of memory"):
        client.chat("test", "hello")


def test_incomplete_stream(monkeypatch):
    client = Client()
    monkeypatch.setattr(client.http, "post", lambda *a, **kw: Response([{"message": {"content": "partial"}}]))
    with pytest.raises(RuntimeError, match="before completion"):
        client.chat("test", "hello")


def test_local_client_ignores_proxy():
    assert not Client().http.trust_env


def test_cancel_before_inference():
    event = threading.Event()
    event.set()
    with pytest.raises(Cancelled):
        Client(event).chat("test", "hello")


def test_real_loopback_stream(monkeypatch):
    """Exercise requests and NDJSON framing against an actual loopback server."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import localocr.ollama as module
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for row in [{"message": {"content": "Figure "}}, {"message": {"content": "evidence"}, "done": True}]:
                self.wfile.write(json.dumps(row).encode() + b"\n")

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(module, "BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        assert Client().chat("vision:tag", "Analyze this", images=["base64-image"]) == "Figure evidence"
        assert received[0]["messages"][1]["images"] == ["base64-image"]
        assert received[0]["stream"] is True
        assert received[0]["options"]["num_ctx"] == 8192
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_safe_runtime_install_and_path_rejection(monkeypatch, tmp_path):
    from io import BytesIO
    import tarfile
    import zstandard
    import localocr.ollama as module

    def archive(name):
        data = BytesIO()
        with tarfile.open(fileobj=data, mode="w") as tar:
            entry = tarfile.TarInfo(name)
            entry.size = 5
            entry.mode = 0o755
            tar.addfile(entry, BytesIO(b"hello"))
        return zstandard.ZstdCompressor().compress(data.getvalue())

    class Download(Response):
        def iter_content(self, size):
            return [self.data]

    monkeypatch.setattr(module, "DATA", tmp_path / "data")
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(module.requests, "get", lambda *a, **kw: Download(archive("bin/ollama")))
    module.install_linux(lambda _: None, threading.Event())
    assert (tmp_path / "data/runtime/bin/ollama").read_bytes() == b"hello"
    with pytest.raises(RuntimeError, match="already exists"):
        module.install_linux(lambda _: None, threading.Event())
    monkeypatch.setattr(module, "DATA", tmp_path / "unsafe-data")
    monkeypatch.setattr(module.requests, "get", lambda *a, **kw: Download(archive("../../escape")))
    with pytest.raises(RuntimeError, match="Unsafe archive"):
        module.install_linux(lambda _: None, threading.Event())
    assert not (tmp_path / "escape").exists()


def test_token_limited_response_is_not_exported_as_complete(monkeypatch):
    client = Client()
    monkeypatch.setattr(client.http, "post", lambda *a, **kw: Response([
        {"message": {"content": "Partial summary"}, "done": True, "done_reason": "length"}
    ]))
    with pytest.raises(RuntimeError, match="output-token limit"):
        client.chat("test", "hello")
