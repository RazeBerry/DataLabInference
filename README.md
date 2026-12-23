# DataLabInference

Unified, torch-free, low-RAM Apple Silicon inference engine for **Datalab / Surya OCR GGUF** models (and future `llama.cpp`-compatible GGUF VLMs).

Defaults to **Metal4 Q8** (`--preset metal4-q8`): official `Q8_0` quantized weights (`surya-2.5-Q8_0.gguf`) paired with isolated Metal 4 kernel patches, ARM NEON sampling, and bounded-memory PDF streaming.

## Modes & Presets

| Option | Values | What It Does |
|---|---|---|
| `--backend` | `server` *(default)*, `native` | Managed patched `llama-server` + streaming client vs zero-HTTP single-process C++ engine |
| `--profile` | `balanced` *(default)*, `low-ram`, `high-throughput` | `balanced` (8 slots, F16 KV), `low-ram` (8 slots, Q8 KV), `high-throughput` (16 slots, Q8 KV) |
| `--preset` | `metal4-q8` *(default)* | Official `Q8_0` quantized weights (or pass `--model` / `--mmproj` / `--prompt` for any GGUF VLM) |
| `--auto-crop` | flag *(off by default)* | Trims wide page margins before encoding and remaps all output bboxes/polygons back to full-page coordinates |

## What Makes It Faster & Lighter

1. **Torch-free streaming & bounded memory:** Streams PDFs directly via `pypdfium2` with periodic handle reopens, `MallocLargeCache=0`, unified KV pooling, disabled prompt-cache accumulation, lean batch scratch (`-b 1024 -ub 512`), and optional `--auto-crop` margin trimming.
2. **Isolated `ggml 1.2.0` Metal patch (`patches/ggml-1.2.0-metal.patch`, ~200 LOC, zero Homebrew edits):**
   - **Gated DeltaNet Conv Fix:** Replaces 1-thread-per-threadgroup decode dispatch with 256-thread threadgroups (`32–75×` kernel speedup).
   - **Metal 4 Tensor FlashAttention (`Q=32`):** Enables Metal 4 tensor FlashAttention on pre-M5 Apple Silicon while keeping faster simdgroup matrix multiply, supporting arbitrary non-multiple-of-64 patch counts (`1.25–1.44×` vision encoder speedup), and removing a redundant inner-loop threadgroup barrier (bitwise identical).
   - **Unused F16 KV-Scratch Fix:** Skips reserving the quantized-KV dequantization scratch buffer when KV is already F16 (`−96 MiB` Metal compute buffer).
   - **`Q8_0` MMA Split-K Tuning:** Sets `nsg=8, nt=2` for `Q8_0` decode matrices `>= 512` rows across `B=8..16`.
3. **Zero-HTTP Native C++ Engine (`--backend native`):**
   - **ARM NEON exact first-index `argmax`** (`11.8–12.6×` faster than scalar CPU sampling, bitwise identical on ties/NaNs/infinities).
   - **Async background image decode & tokenization prefetch** (keeps the GPU loop fed with `<0.1 s` total wait across 24 pages) and automatic KV context scaling for `--slots 12` / `16`.
4. **Official `Q8_0` Quantized Weights (`Metal4 Q8`, default):** Halves decoder weight memory bandwidth (`~0.63 GiB` vs `~1.14 GiB` clean weights) with `+22%` end-to-end speedup over unquantized weights and zero regression on audited numeric recall (`97.02%` vs `96.77%`, `CER ~0.01%`).

## Measured Results vs Stock `surya-ocr 0.23.0` (Apple Silicon, 24 GiB)

| Configuration | Speed (24-page dense tables) | Relative Speed vs Stock | Peak Dirty Footprint (+ Clean Weights) | Audited Numeric Recall |
|---|---:|---:|---:|---:|
| **Original** (`surya-ocr` default) | `12.00 s/pg` (`300 pg/hr`) | `1.00×` | `5.63 GiB` (`+1.14 GiB`; `20.34 GiB` on 96 pp) | `96.77%` (`390/403`) |
| **Streaming** (torch-free + unified KV, stock `ggml`) | `9.54 s/pg` (`377 pg/hr`) | `1.26×` *(paired)* | `2.42 GiB` (`+1.14 GiB`) | `96.77%` (`390/403`) |
| **Metal4 Q8 (`server`, `B=8`)** | **`7.36 s/pg` (`489 pg/hr`)** | **`~1.89×`** *(chained)* | `1.91 GiB` (`+0.63 GiB`) | **`97.02%` (`391/403`, `0` lost)** |
| **Metal4 Q8 (`native`, `B=8`)** | `8.01 s/pg` *(under heavy load)* | — | **`1.28 GiB`** (`+0.63 GiB`) | **`97.02%` (`391/403`, `0` lost)** |
| **Metal4 Q8 (`native`, `B=12`)** | **`7.11 s/pg` engine** *(under heavy load; `506 pg/hr`)* | — | **`1.66 GiB`** (`+0.63 GiB`) | **`97.02%` (`391/403`, `0` lost)** |

## Quickstart

```bash
# 1. Install dependencies (no PyTorch required)
brew install llama.cpp
pip install -e .

# 2. Download official Q8_0 model + vision projector from Hugging Face
hf download datalab-to/surya-ocr-2.5-gguf surya-2.5-Q8_0.gguf surya-2.5-mmproj.gguf

# 3. Build the isolated Metal patch + native C++ binary (~17s, zero Homebrew edits)
datalab-infer --build-metal

# 4. Run OCR (default: Metal4 Q8, managed patched server, balanced profile)
datalab-infer document.pdf --page-range 0-23 --output-dir out_server

# 5. Run zero-HTTP single-process native C++ engine (1.28 GiB @ 8 slots; 1.66 GiB @ 12 slots)
datalab-infer document.pdf --page-range 0-23 --backend native --slots 12 --output-dir out_native

# 6. Trim wide page margins automatically (bboxes remapped to original full-page coordinates)
datalab-infer scanned.pdf --auto-crop --output-dir out_cropped
```

## Future Datalab / GGUF Releases

No weights are bundled. Override `--model`, `--mmproj`, and `--prompt` directly for future Surya releases or other `llama.cpp`-compatible VLMs, or add an entry to `src/datalab_inference/presets.py`.

## License

Apache-2.0. Official model weights follow their respective upstream licenses on Hugging Face.
