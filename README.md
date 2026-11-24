# Local document OCR and citation assistant

A Python/Tk desktop application that processes documents locally with Tesseract and a local Ollama vision model. It produces a candidate BibTeX citation and a separate one-page summary, including analysis of plots and figures. No document is sent to a cloud inference service. Software/model installation requires internet; subsequent analysis works offline once dependencies, language packs and model weights are installed.

## Hardware and model requirements

The default requested tag is **`gemma4:31b`**, now verified in the official Ollama library as a vision model. The GUI also offers Qwen3-VL 8B/32B, Qwen2.5-VL 7B, Gemma 4 12B and a Qwen3-VL 32B Q8 candidate for dual cards, with purpose and memory guidance. For an easier first run on the RTX 3090, select **`qwen3-vl:8b`**.

Ollama currently lists both the RTX 3090 (CC 8.6) and Tesla M40 (CC 5.2); the M40 requires **NVIDIA driver 570 or newer**, with a driver package that actually supports Maxwell. This corrects the earlier unresolved M40 warning. The combined cards have about 48 GiB physical memory, with less available to models. Spreading over the much slower M40 and PCIe may hurt throughput. Startup selection does not reconfigure an existing Ollama service.

See [the compatibility review](MODEL_COMPATIBILITY.md) for verified sources, approximate memory ranges, quality rationale and the procedure for proving actual two-card inference. Fit estimates are not measured guarantees. No NVIDIA GPU execution has been tested in this cloud environment.

## Install and launch

Python **3.12+** is required. On Ubuntu/Debian, install the desktop/OCR dependencies first:

```sh
sudo apt-get update
sudo apt-get install python3-venv python3-tk tesseract-ocr tesseract-ocr-eng
# Optional: enables legacy DOC, ODT and RTF input
sudo apt-get install libreoffice-writer
python3 bootstrap.py
```

`bootstrap.py` creates `.venv`, installs the application and launches the GUI. Use `--no-launch` to install without opening a window. Python packages are version-ranged in `pyproject.toml`, not fully locked; installation uses the configured Python package index. On Windows, use a Python installation with Tcl/Tk, install Tesseract separately and add it to PATH, install Ollama from its official download page, then run `py bootstrap.py`. On macOS, install Python with Tk, Tesseract, and Ollama; NVIDIA GPU acceleration described here applies to Linux/Windows only.

The **Install Ollama (Linux)** button downloads the official HTTPS binary archive into `~/.local/share/localocr/runtime` without root access or executing a remote shell script. It does not install GPU drivers. Alternatively, install Ollama yourself from <https://ollama.com/download>. The app uses only `http://127.0.0.1:11434` for inference and disables HTTP proxy inheritance on that client. Do not expose Ollama's unauthenticated API to a public network. The user-local installer does not overwrite an existing runtime; it rejects unsafe archive paths, unsafe links and special files, and will report an error if an official archive layout is incompatible. Use the official manual installer in that case.

To launch again:

```sh
.venv/bin/python -m localocr
# Windows: .venv\Scripts\python.exe -m localocr
```

## Use

1. Run **Diagnostics** to check NVIDIA detection, OCR and server status.
2. Select the model and GPU mode (`3090`, `m40`, `both`, `auto`, or `cpu`), then **Start / connect**. The app-managed server binds to loopback and remains running after the GUI exits. Its log is `~/.local/share/localocr/server.log`.
3. Verify the model tag, then **Setup / load model**. Missing weights are pulled by the local Ollama server; setup checks vision support and performs a real vision inference warmup. A missing tag, insufficient memory, incompatible CUDA backend, or failed download is reported instead of claiming success.
4. Choose a PDF, DOCX, DOC/ODT/RTF, UTF-8 TXT/Markdown, or image. Select an output folder and OCR language codes (for example `eng` or `eng+deu`; install matching Tesseract language packs).
5. Click **Analyze document**. Results appear in the GUI and in a unique folder under your output location.

**Visual page limit** defaults to `0` (all graphical pages). Setting a positive limit saves inference time; the report identifies omissions. Large scanned files may require many vision calls. Cancel is cooperative between pages and streamed model responses; a blocked request/OCR operation can take up to 180 seconds to return. Closing the GUI cancels work but leaves a started Ollama server running.

## Processing and outputs

PDF extraction is text-first, per page. Sparse/unreadable text triggers Tesseract OCR; pages with raster images, vector drawings, or OCR fallback are rendered and analyzed by the vision model. Images and multipage TIFFs use OCR. DOCX paragraphs, tables and embedded raster images are extracted directly. DOC/ODT/RTF are converted in a temporary LibreOffice profile to PDF. PDFs with passwords must be decrypted before import. UTF-8 text files contain no visual evidence to analyze.

Text is processed in conservative UTF-8 byte-bounded chunks for the 8192-token context, then recursively condensed with visual evidence before final synthesis. Page labels are preserved where available. The model is instructed to treat document contents as untrusted evidence and to flag unreadable chart values. This reduces but cannot eliminate prompt injection or hallucination.

Each completed run creates:

| File | Purpose |
| --- | --- |
| `citation.bib` | Candidate citation of the input document; unknown fields omitted |
| `summary.pdf` | Summary fitted to one A4 page |
| `summary.txt` | Editable summary text |
| `extracted.txt` | Extracted text with source labels |
| `figures.txt` | Vision model's observations of graphical pages/images |
| `report.json` | Model, source, OCR/visual coverage, metadata and warnings |

Review citation metadata against the title page before importing it into a reference manager. Graphical interpretation is approximate: complex plots, tiny labels and equations can be missed. Rendering is bounded to protect memory and vision images are resized to 1600 pixels; tiny chart details may not survive. DOCX text boxes, charts, headers and equations may be incomplete; export complex Word documents to PDF first. Mixed pages with an existing text layer and embedded scanned text may need external OCR preprocessing. Sparse legitimate PDF pages can trigger OCR. One-page export may shrink text; the model is asked for a 350–450-word summary and excessive output is checked. The PDF embeds DejaVu Sans or a system Arial font when available; set `LOCALOCR_FONT` to a TrueType font path for other scripts. Unicode glyph coverage depends on that font; the UTF-8 text output preserves the original model response.

All outputs and temporary conversions stay local. Temporary files are removed after use; output files and Ollama's cached models persist until you delete them. Handle sensitive output folders accordingly. The model's actual GPU placement and Gemma inference need validation on the target hardware; cloud CPU tests cannot establish those.

## Development and validation

```sh
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

The tests exercise real PDF extraction, real Tesseract OCR on a generated scanned PDF, DOCX tables, graphical page selection, BibTeX escaping, cancellation/error handling and single-page PDF export. Pipeline integration uses a deterministic fake model; it does not certify model quality, catalog availability, GPU compatibility or real Ollama inference. The application performs the latter inference smoke check during **Setup / load model** on the target machine.
