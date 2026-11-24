"""Desktop workflow checks. Run under Xvfb or a normal graphical session."""
import time
import tkinter as tk

import pytest

from localocr.gui import App


@pytest.fixture
def desktop():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"GUI test requires a display: {exc}")
    yield root
    root.destroy()


def finish(root, app):
    deadline = time.monotonic() + 15
    while app.busy or not app.events.empty():
        assert time.monotonic() < deadline, "GUI worker did not complete"
        root.update()
        time.sleep(.01)
    root.update()


def test_gui_setup_analyze_and_error_recovery(desktop, ollama_service, monkeypatch, tmp_path):
    import localocr.gui as module
    monkeypatch.setattr(module, "gpu_inventory", lambda: [])
    monkeypatch.setattr(module, "ollama_binary", lambda: "/user-local/runtime/bin/ollama")
    errors = []
    monkeypatch.setattr(module.messagebox, "showerror", lambda *args: errors.append(args))
    app = App(desktop)
    app.model.set("qwen3-vl:8b")
    app.mode.set("cpu")
    app.actions[0].invoke()  # Diagnostics
    finish(desktop, app)
    assert "responding" in app.logs.get("1.0", "end")
    assert "ollama: /user-local/runtime/bin/ollama" in app.logs.get("1.0", "end")
    app.actions[3].invoke()  # Setup / load model
    finish(desktop, app)
    assert "inference passed" in app.logs.get("1.0", "end")
    source = tmp_path / "input.txt"
    source.write_text("A local scientific document with enough textual evidence for a summary.")
    monkeypatch.setattr(module.filedialog, "askopenfilename", lambda **kw: str(source))
    monkeypatch.setattr(module.filedialog, "askdirectory", lambda **kw: str(tmp_path / "outputs"))
    app.pick_file()
    app.pick_output()
    app.actions[4].invoke()  # Analyze
    finish(desktop, app)
    assert "Doe2026" in app.citation.get("1.0", "end")
    assert "local study" in app.summary.get("1.0", "end")
    assert len(list((tmp_path / "outputs").glob("*/summary.pdf"))) == 1
    assert not errors
    ollama_service.state.fail_chat = True
    app.actions[4].invoke()
    finish(desktop, app)
    assert errors
    assert all(str(button["state"]) == "normal" for button in app.actions)


def test_gui_rejects_missing_input_without_worker(desktop, monkeypatch):
    import localocr.gui as module
    errors = []
    monkeypatch.setattr(module.messagebox, "showerror", lambda *args: errors.append(args))
    app = App(desktop)
    app.analyze()
    assert errors
    assert not app.busy
