# Local document OCR and citation assistant

Turn local PDFs, Word documents and images into a candidate BibTeX citation and a separate one-page summary, including plot and figure analysis.

## Quick start and use

On Ubuntu/Debian with **Python 3.12+**, run these commands from the cloned repository directory:

```sh
sudo apt-get update
sudo apt-get install python3-venv python3-tk tesseract-ocr tesseract-ocr-eng
python3 bootstrap.py
```

1. In the GUI, click **Diagnostics**. If Ollama is missing, click **Install Ollama (Linux)** and wait for installation.
2. Choose **`qwen3-vl:8b`** and GPU **`3090`** for a first run. Select `gemma4:31b` if preferred; its memory needs are higher. Use `both` only after checking the [GPU compatibility requirements](MODEL_COMPATIBILITY.md).
3. Click **Start / connect**, then **Setup / load model**. Wait for the model download and successful vision inference check.
4. Browse for a document and an output folder. Keep OCR language `eng` and visual page limit `0` to analyze all graphical pages, or adjust them as needed.
5. Click **Analyze document**. Read the **BibTeX** and **Summary** tabs; the **Activity** tab shows the saved folder. Open `citation.bib`, `summary.pdf` or `summary.txt` there and review the citation, figures and summary against the source.

For later sessions, launch from the repository directory:

```sh
.venv/bin/python -m localocr
```

Windows/macOS and optional document converters are covered in [Installation details](#installation-details). Internet is needed for software/model installation; document processing uses local Tesseract and Ollama and can run offline after setup.

## Hardware and model requirements

The default requested tag is **`gemma4:31b`**, now verified in the official Ollama library as a vision model. The GUI also offers Qwen3-VL 8B/32B, Qwen2.5-VL 7B, Gemma 4 12B and a Qwen3-VL 32B Q8 candidate for dual cards, with purpose and memory guidance. For an easier first run on the RTX 3090, select **`qwen3-vl:8b`**.

Ollama currently lists both the RTX 3090 (CC 8.6) and Tesla M40 (CC 5.2); the M40 requires **NVIDIA driver 570 or newer**, with a driver package that actually supports Maxwell. This corrects the earlier unresolved M40 warning. The combined cards have about 48 GiB physical memory, with less available to models. Spreading over the much slower M40 and PCIe may hurt throughput. Startup selection does not reconfigure an existing Ollama service.

See [the compatibility review](MODEL_COMPATIBILITY.md) for verified sources, approximate memory ranges, quality rationale and the procedure for proving actual two-card inference. Fit estimates are not measured guarantees. No NVIDIA GPU execution has been tested in this cloud environment.

## Installation details

Python **3.12+** and a graphical desktop are required. `bootstrap.py` creates `.venv`, installs the application and launches the GUI; use `python3 bootstrap.py --no-launch` to install without opening a window. Python packages are version-ranged in `pyproject.toml`, not fully locked; installation uses the configured Python package index.

For legacy DOC, ODT and RTF input, also install LibreOffice:

```sh
sudo apt-get install libreoffice-writer
```

On Windows, use Python 3.12+ with Tcl/Tk, install Tesseract separately and add it to PATH, install Ollama from <https://ollama.com/download>, then run `py bootstrap.py` from the repository directory. Launch again with `.venv\Scripts\python.exe -m localocr`. On macOS, install Python with Tk, Tesseract and Ollama, then run `python3 bootstrap.py`; the NVIDIA GPU setup described here applies to Linux/Windows only.

The **Install Ollama (Linux)** button downloads the official HTTPS binary archive into `~/.local/share/localocr/runtime` without root access or executing a remote shell script. It does not install GPU drivers. Alternatively, install Ollama yourself from <https://ollama.com/download>. The app uses only `http://127.0.0.1:11434` for inference and disables HTTP proxy inheritance on that client. Do not expose Ollama's unauthenticated API to a public network. The user-local installer does not overwrite an existing runtime; it rejects unsafe archive paths, unsafe links and special files, and reports incompatible archive layouts. Use the official manual installer in that case.

## Operating notes

GPU mode applies when starting a new server; it cannot reconfigure an existing Ollama service. Stop or configure your existing service separately before changing devices. The app-managed server remains running after the GUI exits; its log is `~/.local/share/localocr/server.log`.

**Visual page limit** defaults to `0` (all graphical pages). A positive limit saves inference time and the report identifies omissions. For OCR languages such as `eng+deu`, install all matching Tesseract language packs first. Large scanned files may require many vision calls. Cancel is cooperative between pages and streamed model responses; a blocked request/OCR operation can take up to 180 seconds to return. Closing the GUI cancels work but leaves a started Ollama server running.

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

The tests exercise real text/scanned PDF extraction, Tesseract OCR, DOCX paragraphs/tables/scanned images, multipage TIFFs, figure selection, BibTeX escaping, cancellation/error handling and one-page PDF export. End-to-end tests use the real HTTP client against a deterministic local Ollama-shaped server. GUI tests exercise diagnostics, model setup, document selection, analysis, displayed outputs and error recovery. They use simulated model responses and do not measure inference quality.

GUI tests require a graphical display and are skipped when one is unavailable. On a headless Linux development machine, install `xvfb` and `xauth`, then run:

```sh
xvfb-run -a .venv/bin/python -m pytest -q
```

Functionality check on 2026-11-24:

- **36 tests passed**, including both GUI tests under a virtual display. The native window was also inspected for visible controls and result tabs.
- Bootstrap installation (`python bootstrap.py --no-launch`), dependency consistency (`pip check`) and Python compilation passed.
- The actual official Linux Ollama archive installed successfully through the app installer, with TLS verification enabled. The installed runtime reported version 0.40.18.
- Real Ollama inference could not be tested: startup needs to create its local key in `~/.ollama`, but this cloud machine's home directory is read-only. No model inference or GPU execution is claimed. This is a cloud validation limitation; on the local workstation, use a writable home directory and **Setup / load model** to perform the real vision warmup.
- Optional LibreOffice conversion was not exercised because LibreOffice is absent here. The RTX 3090/M40 load, per-card allocation, performance and summary accuracy still need validation on the target hardware using [the compatibility procedure](MODEL_COMPATIBILITY.md#validate-on-the-workstation).

The check also fixed loss of OCR text beyond DOCX visual limits, crashes on external DOCX image links, and accepting token-truncated model responses as complete. Diagnostics now recognizes Ollama installed in the app's user-local runtime directory.
