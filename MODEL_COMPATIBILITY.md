# Model and GPU compatibility review

Sources checked on 2026-11-24. These are current documentation/catalog checks, **not measurements on the user's hardware**. No NVIDIA cards or Ollama runtime are available in the development machine.

## RTX 3090 + Tesla M40 24 GB

Ollama's [hardware support page](https://docs.ollama.com/gpu) currently explicitly lists the **RTX 3090 (CC 8.6)** and **Tesla M40 (CC 5.2)**. Its stated minimum driver is 550 for newer GPUs and **570 for CC 5.0–6.2**. NVIDIA's [legacy GPU table](https://developer.nvidia.com/cuda-legacy-gpus) independently identifies M40 as CC 5.2. The earlier blanket suggestion that current Ollama cannot support the M40 was too pessimistic.

Use an NVIDIA proprietary driver branch/package that actually supports both cards and satisfies the current Ollama requirement. Do not assume that a newer driver or an open kernel-module package supports Maxwell. Confirm both GPUs are usable with `nvidia-smi`; the application does not install or replace host drivers. Runtime/backend/model-specific support must still be demonstrated by successful inference, especially for a newly introduced architecture such as Gemma 4.

Two 24-GiB cards provide approximately **48 GiB physical VRAM**, not a contiguous 48-GiB allocation. Context cache, vision projector, activations, runtime buffers, display use, per-device placement and other processes reduce the practical model budget. The M40 has much less compute performance and memory bandwidth than the 3090 and lacks modern tensor cores. PCIe transfers and the slower card can make spreading a model slower than running it on the 3090 alone. NVLink/SLI is not required for layer splitting, and this pair does not form an NVLink memory pool.

According to [Ollama's multi-GPU FAQ](https://docs.ollama.com/faq#how-does-ollama-load-models-on-multiple-gpus), Ollama normally chooses a single GPU when the model fits, otherwise spreads across available GPUs. The app's `both` option exposes the UUIDs and requests spreading with `OLLAMA_SCHED_SPREAD=1`. This is a request to the scheduler, not proof of placement; supported kernels and backend behavior decide the result. An already-running server retains its own configuration. Older/unknown driver cards are excluded from the app's capacity estimates; no driver check alone establishes that a model will execute on both cards.

## Curated local vision choices

Sizes below are the Ollama catalog's approximate **decimal download GB**. Runtime estimates use **GiB** and include rough overhead at the app's 8192-token context. These ranges are planning estimates, not fit guarantees or measured peaks. Tags can change; setup logs the installed model's actual quantization/details. Model accuracy must be compared on representative documents; larger models and Q8 quantization do not guarantee better summaries.

| Tag | Download GB | Estimated runtime GiB | Suggested use |
| --- | ---: | ---: | --- |
| `qwen3-vl:8b` | 6.2 | 10–14 | Recommended first trial on the 3090: multilingual OCR, layouts and chart reasoning |
| `gemma4:12b` | ~8 | 12–17 | Smaller Gemma vision option with comfortable single-card headroom |
| `qwen2.5vl:7b` | 6.0 | 10–14 | Document, chart and OCR alternative for quality comparison |
| `gemma4:31b` | ~20 (llamacpp backend) | 23–28 | Requested model; borderline on one card, potentially useful to split |
| `qwen3-vl:32b` | 21 | 25–31 | Larger Q4 vision candidate; may need two GPUs or CPU offload |
| `qwen3-vl:32b-instruct-q8_0` | 36 | 38–44 | Candidate for two usable 24-GiB cards, at lower throughput |

The selector includes all six, plus editable custom local tags, and single-M40 mode as well as 3090, both, automatic and CPU modes. The app compares estimated working ranges with current free memory for driver-qualified GPUs; it does not simply add every detected card's advertised memory. Estimates do not predict individual layer allocation or host RAM needs.

**Gemma 4 31B is available**, contrary to the earlier unresolved catalog check. The [model page](https://ollama.com/library/gemma4:31b) lists a llamacpp Q4_K_M model with a BF16 vision projector and a draft model, approximately 20 GB combined as displayed. The overall library also offers an MLX backend; the NVIDIA workstation needs the CUDA-compatible Ollama backend, not MLX. Use an up-to-date Ollama release that supports the selected architecture. Do not assume old Qwen minimum versions suffice for Gemma 4.

The [Gemma 4 model card](https://ollama.com/library/gemma4) reports document-understanding performance (OmniDocBench 1.5 average edit distance 0.131 for 31B versus 0.149 for 26B; lower is better). Those publisher results support including it; they do not establish summary factual accuracy on your documents. Its published guidance favors higher visual token budgets for OCR; the app uses Ollama's model/backend defaults, and resizes images to 1600 pixels. Small print can still be missed.

[Qwen3-VL](https://ollama.com/library/qwen3-vl) explicitly describes improved OCR across 32 languages, long-document understanding and fine structure reconstruction; its card specifies Ollama >=0.12.7. The [8B page](https://ollama.com/library/qwen3-vl:8b) reports Q4_K_M weights plus a projector (6.2 GB combined). The [32B Q8 page](https://ollama.com/library/qwen3-vl:32b-instruct-q8_0) confirms a local 36-GB Q8_0 tag. [Qwen2.5-VL](https://ollama.com/library/qwen2.5vl:7b) explicitly targets texts, charts and structured document extraction and specifies Ollama >=0.7.0. None of these minimum versions guarantees Maxwell kernel support in a particular installation.

## Validate on the workstation

1. Run Diagnostics. Check GPU names, compute capabilities, driver versions and free memory. Select `3090` with `qwen3-vl:8b` first, then Setup / load model. Setup performs a real image-color recognition request, checks vision capability and logs loaded model VRAM totals.
2. Try `gemma4:31b` on the 3090. It may fit at 8K context or offload depending on backend and free memory. Do not select a 128K/256K context merely because the model advertises that maximum.
3. To test the combined cards, stop only the Ollama server you own, select `both`, then start and load a model. Run `nvidia-smi -l 1` while processing a document. Inspect per-card Ollama process allocations and `~/.local/share/localocr/server.log` for actual device/layer placement. `/api/ps` aggregate `size_vram` alone cannot establish two-card use. On some platforms process memory is unavailable; use server logs rather than interpreting missing values as success.
4. Compare 3090-only and both-card elapsed time on the same short document. Keep the faster configuration that fits. Try the 36-GB Q8 preset only after both GPUs are demonstrated usable. An unsuccessful two-card load is a compatibility failure, not evidence of a 48-GiB fit.
5. Check extracted text, numbers in charts, citation metadata and summary claims against originals. Tesseract remains the deterministic OCR fallback; vision summaries are not guaranteed OCR transcripts. All inference is local. Cloud tags are rejected, remote-backed model metadata is rejected and app-started servers set `OLLAMA_NO_CLOUD=1`. For an existing service, also disable cloud in that service's configuration.
