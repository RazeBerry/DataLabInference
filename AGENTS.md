# AGENTS.md

DataLabInference is a torch-free, low-RAM OCR engine for Datalab / Surya GGUF models on Apple Silicon. `README.md` covers user-facing options and benchmark results; this file covers what you need to change the code safely.

## Commands

```bash
python3 -m pytest -q                                    # full suite: seconds, no GPU, no weights
PYTHONPATH=src python3 -m datalab_inference.cli --help  # run the CLI without installing
uv tool install --editable .                            # puts `datalab-infer` on PATH; must be editable (see Build)
bash scripts/build_metal.sh                             # same as `datalab-infer --build-metal`
```

Real inference needs Homebrew `llama.cpp` and the Surya GGUFs in the Hugging Face cache (or `--model` / `--mmproj`).

## Layout

| Path | Owns |
|---|---|
| `src/datalab_inference/cli.py` | Arguments, profile overrides, backend dispatch |
| `src/datalab_inference/presets.py` | Model presets, runtime profiles, prompts, HF cache lookup |
| `src/datalab_inference/pages.py` | PDF/image streaming, scaling, blank and runaway detection |
| `src/datalab_inference/auto_crop.py` | Margin trimming and remapping boxes to full-page pixels |
| `src/datalab_inference/parser.py` | Model output to Surya-compatible page dicts |
| `src/datalab_inference/server_backend.py` | Managed `llama-server`, streaming client, checkpoints |
| `src/datalab_inference/native_backend.py` | Runs the C++ engine through JSONL task and output files |
| `native/` | C++ engine, NEON argmax, `llama-server` launcher |
| `patches/ggml-1.2.0-metal.patch` | All ggml Metal kernel changes |

## Build

- Everything built lives in `.build/` (gitignored). Never modify Homebrew's files.
- The code finds `.build/` and `scripts/` relative to the source tree, so a non-editable install cannot find them.
- **Editing the patch alone does nothing on rebuild.** `build_metal.sh` applies it only when `.build/ggml-1.2.0/` does not exist. Move that directory to the Trash first, then rebuild. The script downloads the ggml tarball if it is not in `.build/`; use `--ggml-tarball` to build offline.
- Make kernel changes in the patch file. Edits made only in `.build/ggml-1.2.0/` are untracked and will be lost.
- The patch and tarball hash are pinned to ggml 1.2.0, while the binaries link against or launch Homebrew's `llama.cpp`. After a Homebrew upgrade of `ggml` or `llama.cpp`, rebuild and run a real page before trusting results.
- Do not build the native engine with `-ffast-math`: `argmax_logits.h` depends on strict IEEE comparisons.

## Behaviour to preserve

- **No torch.** Runtime dependencies are Pillow and pypdfium2. `parser.py` uses Surya's own parsers if `surya-ocr` is installed, through a shim that avoids importing torch, and otherwise a built-in parser. Parser changes need checking both ways.
- **Bounded memory.** Pages are streamed through a small queue, and pdfium handles are reopened periodically. Do not collect rendered pages in a list.
- **Both backends agree.** They share `prepare_page`, `build_full_page` and `remap_page_bboxes`, but each has its own fallback for unusable output. Change both together.
- **Coordinates.** The model emits boxes normalised to 0-1000 of the image it was sent. `results.json` always uses full-page pixels, including with `--auto-crop`.
- **Page numbers.** `--page-range` is 0-based; `page` in `results.json` is 1-based.
- **Auto-crop fails safe.** When unsure it crops less; it must never cut content.
- **Duplicated defaults.** The full-page prompt and the default context size (53248 cells, 6656 per slot) exist in both `presets.py` and `native/datalab_infer_native.cpp`. Keep them in sync.

## Traps when running

- The server backend resumes from `pages.jsonl` in the output directory. Failed pages are retried; finished ones are reused. The key covers only the page and source file, not the model, prompt, DPI or crop setting. Use a new `--output-dir` for every comparison or benchmark.
- If the patched server binary is missing, the server backend runs stock ggml instead. Check `metal_patched` in the printed summary before quoting a speed. It is always `false` with `--url`.

## Tests

- Tests must run without a GPU, weights or network. Follow the fake engine and fake client in `tests/test_auto_crop.py`.
- The suite does not exercise the C++ engine, the Metal patch or a real `llama-server`. For changes there, also build and run real pages on the affected backend, and say so if you could not.
- For performance claims, compare against a baseline on the same pages and machine, and report speed, peak memory and accuracy together. Update the README table only with measured numbers.
