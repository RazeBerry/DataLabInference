"""Model, hardware profile, and prompt presets for DataLabInference.

Defaults systematically to Metal4 Q8 (official Q8_0 quantized Surya 2.5 weights).
Pass --model / --mmproj / --prompt to run any other llama.cpp-compatible GGUF VLM.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ModelPreset:
    name: str
    alias: str
    hf_repo: str
    gguf_file: str
    mmproj_file: str
    full_page_prompt: str
    layout_prompt: str
    block_prompt: str
    max_tokens_full_page: int = 12288
    max_tokens_layout: int = 3072
    max_tokens_block: int = 8192


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    slots: int
    ctx_size: int
    per_slot_ctx: int
    batch_size: int
    ubatch_size: int
    mtmd_batch_max_tokens: int
    q8_kv: bool
    client_workers: int
    description: str


SURYA_25_FULL_PAGE_PROMPT = (
    "OCR this image to HTML. Each block is a div with data-label and data-bbox "
    "(x0 y0 x1 y1, normalized 0-1000)."
)
SURYA_25_LAYOUT_PROMPT = (
    "Detect layout blocks on this page. Output each block with its label and normalized 0-1000 bbox."
)
SURYA_25_BLOCK_PROMPT = "OCR this image block to HTML."

DEFAULT_PRESET = "metal4-q8"

MODEL_PRESETS: dict[str, ModelPreset] = {
    "metal4-q8": ModelPreset(
        name="metal4-q8",
        alias="datalab-to/surya-ocr-2.5",
        hf_repo="datalab-to/surya-ocr-2.5-gguf",
        gguf_file="surya-2.5-Q8_0.gguf",
        mmproj_file="surya-2.5-mmproj.gguf",
        full_page_prompt=SURYA_25_FULL_PAGE_PROMPT,
        layout_prompt=SURYA_25_LAYOUT_PROMPT,
        block_prompt=SURYA_25_BLOCK_PROMPT,
    ),
}


RUNTIME_PROFILES: dict[str, RuntimeProfile] = {
    "balanced": RuntimeProfile(
        name="balanced",
        slots=8,
        ctx_size=53248,
        per_slot_ctx=12288,
        batch_size=1024,
        ubatch_size=512,
        mtmd_batch_max_tokens=4096,
        q8_kv=False,
        client_workers=10,
        description="Metal4 Q8 default: official Q8_0 weights + F16 KV + lean batch scratch (~1.9 GiB peak footprint)",
    ),
    "low-ram": RuntimeProfile(
        name="low-ram",
        slots=8,
        ctx_size=49152,
        per_slot_ctx=12288,
        batch_size=1024,
        ubatch_size=512,
        mtmd_batch_max_tokens=4096,
        q8_kv=True,
        client_workers=10,
        description="Official Q8_0 weights + Q8_0 KV cache + lean batch scratch (<1.5 GiB peak footprint)",
    ),
    "high-throughput": RuntimeProfile(
        name="high-throughput",
        slots=16,
        ctx_size=114688,
        per_slot_ctx=12288,
        batch_size=2048,
        ubatch_size=1024,
        mtmd_batch_max_tokens=4096,
        q8_kv=True,
        client_workers=18,
        description="16 concurrent slots with Q8_0 KV cache for high-memory Apple Silicon systems",
    ),
}


def resolve_hf_cached_file(hf_repo: str, filename: str) -> Optional[Path]:
    """Locate a GGUF file in the local HuggingFace cache without importing huggingface_hub."""
    slug = "models--" + hf_repo.replace("/", "--")
    candidates = []
    if os.environ.get("HF_HUB_CACHE"):
        candidates.append(Path(os.environ["HF_HUB_CACHE"]).expanduser())
    if os.environ.get("HF_HOME"):
        candidates.append(Path(os.environ["HF_HOME"]).expanduser() / "hub")
    candidates.append(Path("~/.cache/huggingface/hub").expanduser())
    for root in candidates:
        hub = root / slug / "snapshots"
        if hub.exists():
            matches = sorted(hub.glob(f"*/{filename}"))
            if matches:
                return matches[-1]
    return None


def resolve_model_paths(
    preset_name: str,
    model_override: Optional[Path] = None,
    mmproj_override: Optional[Path] = None,
) -> tuple[ModelPreset, Path, Path]:
    if preset_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {preset_name!r}; choose from {sorted(MODEL_PRESETS)}")
    preset = MODEL_PRESETS[preset_name]
    model_path = model_override or resolve_hf_cached_file(preset.hf_repo, preset.gguf_file)
    mmproj_path = mmproj_override or resolve_hf_cached_file(preset.hf_repo, preset.mmproj_file)
    if model_path is None or not model_path.exists():
        raise FileNotFoundError(
            f"Model GGUF not found ({preset.gguf_file}). Pass --model PATH or download from {preset.hf_repo}."
        )
    if mmproj_path is None or not mmproj_path.exists():
        raise FileNotFoundError(
            f"Multimodal projector not found ({preset.mmproj_file}). Pass --mmproj PATH or download from {preset.hf_repo}."
        )
    return preset, model_path, mmproj_path
