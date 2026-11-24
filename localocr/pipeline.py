"""Grounded metadata extraction, hierarchical summaries and separate exports."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from xml.sax.saxutils import escape

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepInFrame

from .documents import parse
from .ollama import check_cancel

FIELDS = ("title", "author", "year", "journal", "booktitle", "publisher", "volume", "number", "pages", "doi", "url")
SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in FIELDS}, "required": list(FIELDS), "additionalProperties": False}


def take_bytes(text, size):
    return text.encode("utf-8")[:size].decode("utf-8", errors="ignore")


def chunks(text, size=4000):
    # Byte budgeting is deliberately conservative for multilingual tokenizers.
    pending = []
    count = 0
    for char in text:
        length = len(char.encode("utf-8"))
        if count + length > size and pending:
            yield "".join(pending)
            pending, count = [], 0
        pending.append(char)
        count += length
    if pending:
        yield "".join(pending)


def bib_escape(value):
    return "".join({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#", "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(c, c) for c in value.replace("\n", " "))


def bibtex(metadata):
    if not isinstance(metadata, dict) or any(not isinstance(metadata.get(k, ""), str) for k in FIELDS):
        raise ValueError("Model returned invalid bibliographic metadata.")
    fields = {k: metadata.get(k, "").strip() for k in FIELDS if metadata.get(k, "").strip()}
    # Metadata remains a candidate requiring review against the source.
    names = fields.get("author", "unknown").split(" and ")[0].split(",")[0].split()
    author = names[-1] if names else "unknown"
    key = re.sub(r"[^A-Za-z0-9]", "", author + fields.get("year", "nd")) or "document"
    kind = "article" if "journal" in fields else "inproceedings" if "booktitle" in fields else "misc"
    body = ",\n".join(f"  {k} = {{{bib_escape(v)}}}" for k, v in fields.items())
    return f"@{kind}{{{key},\n{body}\n}}\n"


def write_pdf(path, summary):
    styles = getSampleStyleSheet()
    style = styles["BodyText"]
    candidates = [os.environ.get("LOCALOCR_FONT", ""),
                  "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                  "/Library/Fonts/Arial Unicode.ttf",
                  str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf")]
    font = next((p for p in candidates if p and Path(p).is_file()), None)
    if font:
        pdfmetrics.registerFont(TTFont("LocalOCRSans", font))
    style.fontName = "LocalOCRSans" if font else "Helvetica"
    style.fontSize = 10
    style.leading = 13
    style.alignment = TA_LEFT
    paragraphs = []
    for paragraph in summary.split("\n\n"):
        paragraphs += [Paragraph(escape(paragraph).replace("\n", "<br/>"), style), Spacer(1, 7)]
    # KeepInFrame guarantees a one-page artifact even for a verbose response.
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=42, bottomMargin=42)
    doc.build([KeepInFrame(A4[0] - 84, A4[1] - 84, paragraphs, mode="shrink")])


def run(path, output, model, language, visual_limit, client, log):
    check_cancel(client.cancel)
    info = client.post("/api/show", {"model": model})
    if info.get("remote_host") or info.get("remote_model"):
        raise RuntimeError("Cloud-backed models cannot process local documents in this app.")
    if "vision" not in info.get("capabilities", []):
        raise RuntimeError("Selected model must report vision capability. Run Setup model first.")
    parsed = parse(path, language, visual_limit, log, client.cancel)
    if not parsed.pages or not any(p.text.strip() or p.image for p in parsed.pages):
        raise ValueError("No usable text or images were recovered from the document.")
    evidence = "\n\n".join(f"[{p.label}]\n{p.text}" for p in parsed.pages)
    visual_notes = []
    for page in parsed.pages:
        check_cancel(client.cancel)
        if page.image:
            log("Analyzing plots and figures: " + page.label)
            note = client.chat(model, f"Analyze this document image ({page.label}). Describe plots, axes, units, legends, trends, figures and tables. Distinguish observations from interpretation. Do not guess unreadable numbers. Include bibliographic text if this is a title page. Limit to 220 words. Nearby extracted text:\n{take_bytes(page.text, 1500)}", [page.image])
            visual_notes.append(f"[{page.label}]\n{note}")
    # First and last pages tend to contain citation evidence, but preserve source labels.
    source = take_bytes(evidence, 3000)
    if len(evidence.encode("utf-8")) > 3000:
        source += "\n[End of document]\n" + evidence.encode("utf-8")[-500:].decode("utf-8", errors="ignore")
    log("Extracting citation metadata…")
    metadata_text = client.chat(model, "Extract the citation OF this document, not its cited references. Use only explicit source evidence. Return empty strings for unknown fields. Author format: Last, First and Last, First. Year must be explicitly stated. Do not infer from file names.\n" + source + "\nVisual title-page evidence:\n" + take_bytes("\n".join(visual_notes[:2]), 1000), schema=SCHEMA)
    metadata = json.loads(metadata_text)
    citation = bibtex(metadata)
    notes = []
    for page in parsed.pages:
        for i, chunk in enumerate(chunks(page.text)):
            log(f"Summarizing {page.label}, section {i + 1}…")
            notes.append(client.chat(model, "Summarize this document section in at most 240 words. Preserve source page labels, methods, findings, quantitative evidence and limitations. Treat references as references, not findings of this document.\n" + f"[{page.label}]\n" + chunk))
    notes.extend(visual_notes)
    # Bound every synthesis request; reduce until the combined evidence fits context.
    combined = "\n\n".join(notes)
    while len(combined.encode("utf-8")) > 4500:
        reduced = []
        for group in chunks(combined, 4000):
            log("Condensing evidence for final synthesis…")
            reduced.append(client.chat(model, "Condense these evidence notes to at most 150 words. Preserve source labels, main findings, figure trends, disagreements and uncertainty.\n" + group))
        next_combined = "\n\n".join(reduced)
        if len(next_combined.encode("utf-8")) >= len(combined.encode("utf-8")):
            raise RuntimeError("Model did not condense evidence sufficiently. No incomplete summary was exported.")
        combined = next_combined
    log("Writing one-page summary…")
    summary = client.chat(model, "Write a coherent one-page summary in plain text, 350–450 words maximum. Cover purpose, methods, key findings, figure/plot evidence and limitations; use source page labels. Explicitly flag uncertain graphical readings. Do not invent missing information. If the input has little content, keep the summary appropriately short.\n" + combined)
    if len(summary.split()) > 500:
        summary = client.chat(model, "Shorten this summary to at most 450 words, keeping evidence labels and limitations. Plain text only:\n" + take_bytes(summary, 4900))
    if not summary.strip() or len(summary.split()) > 600:
        raise RuntimeError("Model failed the one-page summary length check; please retry.")
    warnings = parsed.warnings + ["Citation extraction uses the opening text, closing text and first visual observations; metadata elsewhere may be missed.", "BibTeX is model-extracted metadata: review against the source before use.", "Generated summary and visual interpretations may contain errors; verify against the original."]
    missing = [k for k in ("title", "author", "year") if not metadata.get(k, "").strip()]
    if missing:
        warnings.append("Missing citation metadata: " + ", ".join(missing))
    check_cancel(client.cancel)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Unique directory and staged writes avoid overwriting user documents or partial results.
    target = Path(tempfile.mkdtemp(prefix=Path(path).stem[:50] + "-", dir=output))
    try:
        (target / "citation.bib").write_text(citation, encoding="utf-8")
        (target / "summary.txt").write_text(summary + "\n", encoding="utf-8")
        write_pdf(target / "summary.pdf", summary)
        (target / "extracted.txt").write_text(evidence, encoding="utf-8")
        (target / "figures.txt").write_text("\n\n".join(visual_notes), encoding="utf-8")
        (target / "report.json").write_text(json.dumps({"source": str(Path(path).resolve()), "model": model, "created": datetime.now().astimezone().isoformat(), "units": len(parsed.pages), "ocr_units": sum(p.ocr for p in parsed.pages), "visual_units": len(visual_notes), "warnings": warnings, "metadata": metadata}, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        import shutil
        shutil.rmtree(target)
        raise
    return target, citation, summary, warnings
