"""Curated local vision models and deliberately approximate capacity guidance.

Catalog sources and verification date are recorded in MODEL_COMPATIBILITY.md.
Working-memory ranges include estimated 8K context/vision overhead, not benchmarks.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    tag: str
    download_gb: float  # Decimal GB as displayed by Ollama, NOT runtime GiB.
    working_gib: tuple[float, float]
    purpose: str


MODELS = (
    Model("gemma4:31b", 20, (23, 28), "Requested model; strong published document-understanding results. Tight on one 24-GiB card."),
    Model("qwen3-vl:8b", 6.2, (10, 14), "Recommended starting point on the 3090: multilingual OCR, layouts and charts; lower memory use."),
    Model("gemma4:12b", 8, (12, 17), "Smaller Gemma 4 vision alternative with more headroom for document summaries."),
    Model("qwen2.5vl:7b", 6, (10, 14), "Document/OCR and chart-focused alternative; useful for comparison against Qwen3-VL."),
    Model("qwen3-vl:32b", 21, (25, 31), "Larger vision model; tight on one card, dual GPU or CPU offload may be needed."),
    Model("qwen3-vl:32b-instruct-q8_0", 36, (38, 44), "Dual 24-GiB candidate: higher precision; slower, and accuracy improvement is not guaranteed."),
)
CATALOG = {m.tag: m for m in MODELS}


def driver_eligible(card):
    """Driver prerequisite only; does not prove a backend can execute this model."""
    try:
        driver = int(card.get("driver", "").split(".")[0])
        cc = float(card.get("compute_cap", ""))
    except (ValueError, TypeError):
        return False
    return cc >= 5 and driver >= (570 if cc <= 6.2 else 550)


def selected_cards(cards, mode):
    if mode == "cpu":
        return []
    if mode in {"3090", "m40"}:
        return [c for c in cards if mode in c["name"].lower()]
    return cards


def capacity_report(model, cards, mode):
    selected = selected_cards(cards, mode)
    eligible = [c for c in selected if driver_eligible(c)]
    lines = []
    if any("m40" in c["name"].lower() for c in selected):
        lines.append("M40: compute capability 5.2; Ollama lists support with NVIDIA driver >=570. Actual model/backend compatibility still needs inference validation.")
    for card in selected:
        lines.append(f"{card['name']}: {card['memory_mib']/1024:.1f} GiB total; "
                     + (f"{card['free_mib']/1024:.1f} GiB free" if card.get("free_mib") is not None else "free memory unknown")
                     + f"; driver {card.get('driver', 'unknown')}; CC {card.get('compute_cap', 'unknown')}")
    if len(eligible) < len(selected):
        lines.append("Cards with missing/insufficient driver or compute-capability data are excluded from capacity estimates.")
    if mode == "auto":
        lines.append("Auto: Ollama prefers one GPU if the model fits; otherwise it may split across GPUs.")
    elif mode == "both":
        lines.append("Dual GPU requests layer spreading over PCIe; memory is not a single pool. The M40 can substantially reduce speed. No NVLink is required.")
    spec = CATALOG.get(model)
    if not spec:
        return "\n".join(lines + ["Custom tag: no curated memory/quality estimate; inspect model metadata and test inference."])
    low, high = spec.working_gib
    lines += [spec.purpose, f"Download ~{spec.download_gb:g} GB; estimated working memory {low:g}–{high:g} GiB at 8192 context tokens (not a measured guarantee)."]
    budgets = [c.get("free_mib", c["memory_mib"]) / 1024 for c in eligible]
    if not budgets:
        lines.append("No driver-qualified GPU budget available. CPU/RAM offload may still run locally, much more slowly.")
    else:
        single = max(budgets)
        dual = sum(budgets)
        if single >= high:
            lines.append("Estimated fit on one selected GPU, including approximate overhead.")
        elif single >= low:
            lines.append("Single-GPU fit is borderline: context/vision buffers may cause offload or OOM.")
        elif mode in {"auto", "both"} and len(budgets) > 1 and dual >= high:
            lines.append("Estimated dual-GPU candidate; requires both GPUs to be usable by the same Ollama backend.")
        elif mode in {"auto", "both"} and len(budgets) > 1 and dual >= low:
            lines.append("Dual-GPU memory is borderline; expect possible CPU offload or OOM.")
        else:
            lines.append("Estimated GPU memory is insufficient; choose a smaller model or accept CPU offload.")
    lines.append("Model size is not evidence of summary accuracy. Check citation facts, OCR and figure readings against your own documents.")
    return "\n".join(lines)
