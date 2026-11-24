"""Real parsers/OCR/exports with HTTP-level model simulation."""
import json

import fitz
from docx import Document
from PIL import Image, ImageDraw, ImageFont
import pytest
import requests

from localocr.ollama import Client
from localocr.pipeline import run


@pytest.mark.parametrize("kind", ["pdf", "scan", "docx", "txt", "tiff"])
def test_document_to_exports_over_http(tmp_path, ollama_service, kind):
    text = "LOCAL DOCUMENT STUDY 12345"
    image = Image.new("RGB", (1600, 350), "white")
    ImageDraw.Draw(image).text((60, 80), text, font=ImageFont.truetype("DejaVuSans.ttf", 50), fill="black")
    png = tmp_path / "scan.png"
    image.save(png)
    if kind in {"pdf", "scan"}:
        source = tmp_path / "input.pdf"
        with fitz.open() as pdf:
            page = pdf.new_page(width=800, height=300)
            if kind == "scan":
                page.insert_image(fitz.Rect(0, 0, 800, 175), filename=str(png))
            else:
                page.insert_text((50, 50), text + " scientific evidence and a representative plotted trend.")
                page.draw_line(fitz.Point(60, 150), fitz.Point(200, 100))
            pdf.save(source)
    elif kind == "docx":
        source = tmp_path / "input.docx"
        doc = Document()
        doc.add_paragraph(text + " scientific evidence in a Word document.")
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Measured value 12345"
        doc.add_picture(str(png))
        doc.save(source)
    elif kind == "tiff":
        source = tmp_path / "input.tiff"
        image.save(source, save_all=True, append_images=[image.copy()])
    else:
        source = tmp_path / "input.txt"
        source.write_text(text + " scientific evidence in plain text.", encoding="utf-8")
    client = Client()
    assert client.ready()
    client.prepare("qwen3-vl:8b", lambda _: None, "cpu")
    target, citation, summary, warnings = run(source, tmp_path / "outputs", "qwen3-vl:8b", "eng", 0, client, lambda _: None)
    assert set(p.name for p in target.iterdir()) == {"citation.bib", "summary.pdf", "summary.txt", "extracted.txt", "figures.txt", "report.json"}
    assert text in (target / "extracted.txt").read_text()
    assert "Doe2026" in citation
    assert "local study" in summary
    report = json.loads((target / "report.json").read_text())
    assert report["ocr_units"] == {"scan": 1, "tiff": 2}.get(kind, 0)
    assert report["visual_units"] == {"txt": 0, "tiff": 2}.get(kind, 1)
    assert warnings
    with fitz.open(target / "summary.pdf") as pdf:
        assert len(pdf) == 1
        assert "local study" in pdf[0].get_text()


def test_inference_failure_leaves_no_exports(tmp_path, ollama_service):
    source = tmp_path / "input.txt"
    source.write_text("A useful local scientific document with meaningful textual evidence.")
    ollama_service.state.fail_chat = True
    with pytest.raises(requests.HTTPError, match="500"):
        run(source, tmp_path / "outputs", "qwen3-vl:8b", "eng", 0, Client(), lambda _: None)
    assert not (tmp_path / "outputs").exists()
