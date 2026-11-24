"""Text-first parsing with per-page OCR and bounded page rendering."""
from __future__ import annotations

from dataclasses import dataclass, field
import base64
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import tempfile

import fitz
from PIL import Image, ImageOps
import pytesseract
from docx import Document

from .ollama import check_cancel

SUPPORTED = {".pdf", ".docx", ".doc", ".odt", ".rtf", ".txt", ".md", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MAX_PIXELS = 24_000_000


@dataclass
class Page:
    label: str
    text: str
    image: str | None = None
    ocr: bool = False


@dataclass
class Parsed:
    pages: list[Page] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def readable(text):
    chars = [c for c in text if not c.isspace()]
    return len(chars) >= 40 and sum(c.isalnum() for c in chars) / len(chars) > .4 and text.count("\ufffd") < len(chars) * .05


def encode_image(image):
    image = image.convert("RGB")
    image.thumbnail((1600, 1600))
    out = BytesIO()
    image.save(out, format="JPEG", quality=85)
    return base64.b64encode(out.getvalue()).decode("ascii")


def ocr(image, language):
    if not shutil.which("tesseract"):
        raise RuntimeError("OCR is required but Tesseract is missing. Install Tesseract and the requested language data, then retry.")
    try:
        return pytesseract.image_to_string(image, lang=language, timeout=180).strip()
    except (RuntimeError, pytesseract.TesseractError) as exc:
        raise RuntimeError(f"Tesseract OCR failed ({language}): {exc}") from exc


def parse_pdf(path, language, visual_limit, log, cancel):
    result = Parsed()
    visual_count = 0
    omitted = 0
    with fitz.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs must be decrypted locally before import.")
        for i, page in enumerate(pdf):
            check_cancel(cancel)
            log(f"Parsing page {i + 1}/{len(pdf)}…")
            text = page.get_text("text", sort=True).strip()
            needs_ocr = not readable(text)
            graphical = needs_ocr or bool(page.get_images()) or bool(page.get_drawings())
            retain = graphical and (visual_limit == 0 or visual_count < visual_limit)
            image = None
            if needs_ocr or retain:
                scale = min(2.5 if needs_ocr else 1.7, (MAX_PIXELS / max(1, page.rect.width * page.rect.height)) ** .5)
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            if needs_ocr:
                text = ocr(image, language)
            if retain:
                visual_count += 1
            elif graphical:
                omitted += 1
            if not text.strip():
                result.warnings.append(f"Page {i + 1}: no text recovered; visual evidence may still be available.")
            result.pages.append(Page(f"page {i + 1}", text, encode_image(image) if retain else None, needs_ocr))
    if omitted:
        result.warnings.append(f"Visual analysis limit omitted {omitted} graphical pages. Set visual page limit to 0 to analyze all.")
    return result


def parse(path, language, visual_limit, log, cancel):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError("Unsupported document type: " + suffix)
    if suffix == ".pdf":
        return parse_pdf(path, language, visual_limit, log, cancel)
    if suffix in {".doc", ".odt", ".rtf"}:
        office = shutil.which("libreoffice") or shutil.which("soffice")
        if not office:
            raise RuntimeError("LibreOffice is required to convert DOC, ODT and RTF files to PDF.")
        with tempfile.TemporaryDirectory(prefix="localocr-office-") as tmp:
            profile = (Path(tmp) / "profile").as_uri()
            run = subprocess.run([office, f"-env:UserInstallation={profile}", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(path.resolve())], capture_output=True, text=True, timeout=180)
            converted = Path(tmp) / (path.stem + ".pdf")
            if run.returncode or not converted.exists():
                raise RuntimeError("LibreOffice conversion failed: " + run.stderr[:1000])
            return parse_pdf(converted, language, visual_limit, log, cancel)
    if suffix in {".txt", ".md"}:
        return Parsed([Page("document text", path.read_text(encoding="utf-8-sig"))])
    if suffix == ".docx":
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs)
        text += "\n" + "\n".join(" | ".join(cell.text for cell in row.cells) for table in doc.tables for row in table.rows)
        result = Parsed([Page("document text (DOCX; no page numbers)", text)])
        image_rels = [rel for rel in doc.part.rels.values() if "image" in rel.reltype]
        external = sum(rel.is_external for rel in image_rels)
        if external:
            result.warnings.append(f"Skipped {external} externally linked DOCX images; only embedded local images are analyzed.")
        pictures = [rel.target_part for rel in image_rels if not rel.is_external]
        needs_ocr = not readable(text)
        for i, part in enumerate(pictures):
            check_cancel(cancel)
            retain = visual_limit == 0 or i < visual_limit
            if not retain and not needs_ocr:
                continue
            try:
                with Image.open(BytesIO(part.blob)) as picture:
                    picture = ImageOps.exif_transpose(picture).convert("RGB")
                    recovered = ocr(picture, language) if needs_ocr else ""
                    result.pages.append(Page(f"embedded image {i + 1}", recovered, encode_image(picture) if retain else None, needs_ocr))
            except (OSError, Image.DecompressionBombError) as exc:
                result.warnings.append(f"Embedded image {i + 1} could not be decoded: {exc}")
        if visual_limit and len(pictures) > visual_limit:
            result.warnings.append(f"Visual limit omitted {len(pictures) - visual_limit} DOCX images from vision analysis; required OCR was still processed.")
        result.warnings.append("DOCX floating text boxes, equations and charts may be incomplete. Export to PDF for layout-aware figure analysis.")
        return result
    result = Parsed()
    with Image.open(path) as source:
        for i in range(getattr(source, "n_frames", 1)):
            check_cancel(cancel)
            source.seek(i)
            image = ImageOps.exif_transpose(source).convert("RGB")
            if image.width * image.height > MAX_PIXELS:
                raise ValueError("Image exceeds 24 megapixels; resize it before OCR.")
            retain = visual_limit == 0 or i < visual_limit
            result.pages.append(Page(f"image {i + 1}", ocr(image, language), encode_image(image) if retain else None, True))
            if not retain:
                result.warnings.append(f"Image {i + 1}: visual analysis omitted by limit; OCR included.")
    return result
