import json
import threading

import fitz
import pytest

from localocr.pipeline import FIELDS, bibtex, run, write_pdf


class FakeClient:
    def __init__(self):
        self.cancel = threading.Event()
        self.prompts = []

    def post(self, endpoint, payload):
        return {"capabilities": ["completion", "vision"]}

    def chat(self, model, prompt, images=None, schema=None):
        self.prompts.append((prompt, images))
        if schema:
            return json.dumps({k: {"title": "A Document", "author": "Doe, Jane", "year": "2025", "journal": "Journal"}.get(k, "") for k in FIELDS})
        return "The document describes a local study. Results are limited by the supplied evidence [page 1]."


def test_outputs_and_single_page_pdf(tmp_path):
    source = tmp_path / "source.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 60), "A scientific study with enough text to provide meaningful document extraction evidence.")
        page.draw_rect(fitz.Rect(60, 100, 200, 200))
        pdf.save(source)
    client = FakeClient()
    target, citation, summary, warnings = run(source, tmp_path / "results", "test:vision", "eng", 0, client, lambda _: None)
    assert set(p.name for p in target.iterdir()) == {"citation.bib", "summary.txt", "summary.pdf", "extracted.txt", "figures.txt", "report.json"}
    assert "@article{Doe2025" in citation
    assert any(images for _, images in client.prompts)
    with fitz.open(target / "summary.pdf") as pdf:
        assert len(pdf) == 1
        assert "local study" in pdf[0].get_text()
    assert json.loads((target / "report.json").read_text())["visual_units"] == 1
    assert warnings
    target2, *_ = run(source, tmp_path / "results", "test:vision", "eng", 0, client, lambda _: None)
    assert target != target2


def test_pdf_long_content_one_page(tmp_path):
    path = tmp_path / "summary.pdf"
    write_pdf(path, "\n\n".join(["Meaningful findings & evidence. " * 40] * 8))
    with fitz.open(path) as pdf:
        assert len(pdf) == 1
        assert "Meaningful" in pdf[0].get_text()


def test_bibtex_escapes_and_unknowns():
    bib = bibtex({"title": "A {study} & 50%_test", "author": "Doe, Jane"})
    assert r"\{study\} \& 50\%\_test" in bib
    assert "year =" not in bib
    assert "@misc" in bib
    with pytest.raises(ValueError):
        bibtex({"year": 2025})


def test_model_without_vision_is_rejected(tmp_path):
    client = FakeClient()
    client.post = lambda *args: {"capabilities": ["completion"]}
    with pytest.raises(RuntimeError, match="vision"):
        run(tmp_path / "missing.pdf", tmp_path, "text", "eng", 0, client, lambda _: None)


def test_multilingual_chunks_preserve_text_with_byte_budget():
    from localocr.pipeline import chunks
    text = "Research café 数据 📊 " * 800
    parts = list(chunks(text))
    assert "".join(parts) == text
    assert all(len(p.encode("utf-8")) <= 4000 for p in parts)


def test_unusual_author_does_not_crash():
    assert "@misc{unknownnd" in bibtex({"author": ","})
