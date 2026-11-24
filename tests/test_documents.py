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
