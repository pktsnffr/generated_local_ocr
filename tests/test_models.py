import pytest

from localocr.models import capacity_report, driver_eligible
from localocr.ollama import Client, gpu_inventory, validate_local_model


def card(name, uuid, driver="570.100", cc="8.6", free=24000):
    return dict(name=name, uuid=uuid, index="0", memory_mib=24576,
                free_mib=free, driver=driver, compute_cap=cc)


def test_legacy_driver_requirement():
    assert not driver_eligible(card("Tesla M40", "M", "550.90", "5.2"))
    assert driver_eligible(card("Tesla M40", "M", "570.100", "5.2"))
    assert driver_eligible(card("RTX 3090", "R", "550.90", "8.6"))
    assert not driver_eligible(dict(name="unknown"))


def test_dual_capacity_excludes_unqualified_m40():
    cards = [card("RTX 3090", "R"), card("Tesla M40", "M", "550.90", "5.2")]
    report = capacity_report("qwen3-vl:32b-instruct-q8_0", cards, "both")
    assert "insufficient" in report
    assert "Estimated dual-GPU candidate" not in report
    cards[1]["driver"] = "570.100"
    report = capacity_report("qwen3-vl:32b-instruct-q8_0", cards, "both")
    assert "Estimated dual-GPU candidate" in report
    assert "same Ollama backend" in report


def test_free_memory_and_device_selection_affect_capacity():
    cards = [card("RTX 3090", "R", free=5000), card("Tesla M40", "M", cc="5.2")]
    assert "insufficient" in capacity_report("qwen3-vl:8b", cards, "3090")
    assert "fit on one" in capacity_report("qwen3-vl:8b", cards, "m40")
    assert "No driver-qualified GPU budget" in capacity_report("qwen3-vl:8b", cards, "cpu")
    assert "borderline" in capacity_report("gemma4:31b", [card("RTX 3090", "R", free=24576)], "3090")


def test_inventory_reports_free_memory_and_driver(monkeypatch):
    import localocr.ollama as module
    from types import SimpleNamespace
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="0, NVIDIA RTX 3090, 24576, GPU-R, 22000, 8.6, 570.100\n"))
    result = gpu_inventory()[0]
    assert result["free_mib"] == 22000
    assert result["driver"] == "570.100"
    assert result["compute_cap"] == "8.6"


def test_both_start_rejects_old_m40_driver(monkeypatch):
    import localocr.ollama as module
    monkeypatch.setattr(module, "gpu_inventory", lambda: [card("RTX 3090", "R"), card("Tesla M40", "M", "550.90", "5.2")])
    monkeypatch.setattr(module, "ollama_binary", lambda: "/fake/ollama")
    client = Client()
    monkeypatch.setattr(client, "ready", lambda: False)
    with pytest.raises(RuntimeError, match=">=570"):
        client.start("both", lambda _: None)


def test_local_only_tags():
    for tag in ("gemma4:31b-cloud", "qwen3-vl:cloud"):
        with pytest.raises(ValueError, match="local"):
            validate_local_model(tag)
    validate_local_model("gemma4:31b")


def test_prepare_rejects_remote_alias(monkeypatch):
    import localocr.ollama as module
    from types import SimpleNamespace
    client = Client()
    monkeypatch.setattr(module, "gpu_inventory", lambda: [])
    monkeypatch.setattr(client.http, "get", lambda *a, **kw: SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"models": [{"name": "alias:latest"}]}))
    monkeypatch.setattr(client, "post", lambda *a: {"remote_host": "https://ollama.com", "capabilities": ["vision"]})
    with pytest.raises(RuntimeError, match="Cloud-backed"):
        client.prepare("alias:latest", lambda _: None)
