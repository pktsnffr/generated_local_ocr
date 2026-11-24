import threading

import fitz
from PIL import Image, ImageDraw, ImageFont
from docx import Document
import pytest

from localocr.documents import parse, readable
from localocr.ollama import Cancelled


def test_pdf_text_and_graphics(tmp_path):
    path = tmp_path / "source.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((70, 70), "A scientific document with enough real text to avoid optical character recognition.")
        page.draw_rect(fitz.Rect(60, 100, 200, 200))
        pdf.save(path)
    result = parse(path, "eng", 0, lambda _: None, threading.Event())
    assert "scientific" in result.pages[0].text
    assert not result.pages[0].ocr
    assert result.pages[0].image


def test_scanned_pdf_uses_real_tesseract(tmp_path):
    image = Image.new("RGB", (1600, 400), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 50)
    draw.text((60, 100), "LOCAL OCR VALIDATION 12345", fill="black", font=font)
    png = tmp_path / "scan.png"
    image.save(png)
    path = tmp_path / "scan.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page(width=800, height=200)
        page.insert_image(page.rect, filename=str(png))
        pdf.save(path)
    result = parse(path, "eng", 0, lambda _: None, threading.Event())
    assert result.pages[0].ocr
    assert "LOCAL OCR VALIDATION 12345" in result.pages[0].text


def test_docx_text_and_table(tmp_path):
    path = tmp_path / "source.docx"
    doc = Document()
    doc.add_paragraph("An article paragraph.")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "Table evidence"
    doc.save(path)
    result = parse(path, "eng", 0, lambda _: None, threading.Event())
    assert "Table evidence" in result.pages[0].text


def test_limit_does_not_omit_text(tmp_path):
    path = tmp_path / "plots.pdf"
    with fitz.open() as pdf:
        for i in range(3):
            page = pdf.new_page()
            page.insert_text((60, 60), f"Page {i} has enough meaningful textual evidence to avoid OCR fallback.")
            page.draw_rect(fitz.Rect(60, 100, 200, 200))
        pdf.save(path)
    result = parse(path, "eng", 1, lambda _: None, threading.Event())
    assert len(result.pages) == 3
    assert sum(bool(p.image) for p in result.pages) == 1
    assert "2 graphical pages" in result.warnings[0]


def test_cancellation(tmp_path):
    path = tmp_path / "source.pdf"
    with fitz.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    event = threading.Event()
    event.set()
    with pytest.raises(Cancelled):
        parse(path, "eng", 0, lambda _: None, event)


def test_readability():
    assert not readable("\ufffd" * 100)
    assert not readable("x")
    assert readable("This is a useful paragraph with real natural language content.")


def test_docx_visual_limit_preserves_required_ocr(tmp_path):
    doc = Document()
    font = ImageFont.truetype("DejaVuSans.ttf", 50)
    labels = ("FIRST SCANNED PAGE 12345", "SECOND SCANNED PAGE 67890")
    for index, label in enumerate(labels):
        image = Image.new("RGB", (1800, 400), "white")
        ImageDraw.Draw(image).text((50, 100), label, font=font, fill="black")
        path = tmp_path / f"scan-{index}.png"
        image.save(path)
        doc.add_picture(str(path))
    path = tmp_path / "scanned.docx"
    doc.save(path)

    result = parse(path, "eng", 1, lambda _: None, threading.Event())

    text = "\n".join(page.text for page in result.pages)
    assert all(label in text for label in labels)
    assert sum(page.ocr for page in result.pages) == 2
    assert sum(bool(page.image) for page in result.pages) == 1
    assert any("1 DOCX images from vision analysis" in warning for warning in result.warnings)


def test_docx_external_image_is_skipped_without_losing_text(tmp_path):
    from docx.opc.constants import RELATIONSHIP_TYPE

    doc = Document()
    doc.add_paragraph("A document with enough useful text to read without optical character recognition.")
    doc.part.rels.get_or_add_ext_rel(RELATIONSHIP_TYPE.IMAGE, "https://example.invalid/linked.png")
    path = tmp_path / "linked.docx"
    doc.save(path)

    result = parse(path, "eng", 0, lambda _: None, threading.Event())

    assert "enough useful text" in result.pages[0].text
    assert any("externally linked" in warning for warning in result.warnings)
