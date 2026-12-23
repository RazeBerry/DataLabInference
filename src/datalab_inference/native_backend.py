"""Zero-HTTP single-process native C++ fast-path backend (libllama + libmtmd + patched Metal4)."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional

from PIL import Image

from .auto_crop import Box, region_size, remap_page_bboxes
from .pages import PageSource, prepare_page
from .parser import build_full_page, clean_html, make_block, make_page, parse_full_page
from .presets import ModelPreset, RuntimeProfile


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def locate_native_binary() -> tuple[Path, Optional[Path]]:
    """Return (native_binary, patched_ggml_lib_dir_or_None)."""
    build_root = repo_root() / ".build"
    binary = build_root / "bin" / "datalab-infer-native"
    if not binary.exists() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(
            f"Native binary not found at {binary}. Run `datalab-infer --build-metal` or `scripts/build_metal.sh` first."
        )
    stage_lib = build_root / "ggml-stage" / "lib"
    return binary, (stage_lib if stage_lib.exists() else None)


def run_native_backend(
    input_path: Path,
    output_dir: Path,
    preset: ModelPreset,
    profile: RuntimeProfile,
    model_path: Path,
    mmproj_path: Path,
    page_range: Optional[list[int]] = None,
    dpi: int = 192,
    prompt_override: Optional[str] = None,
    use_metal_patch: bool = True,
    verbose: bool = False,
    auto_crop: bool = False,
) -> dict:
    """Run full-page OCR in a single native C++ process (no HTTP server, no base64 overhead)."""
    t0 = time.monotonic()
    binary, stage_lib = locate_native_binary()
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = prompt_override or preset.full_page_prompt

    with tempfile.TemporaryDirectory(prefix="datalab_native_", dir=output_dir) as tmp:
        tmp_dir = Path(tmp)
        img_dir = tmp_dir / "imgs"
        img_dir.mkdir()
        tasks_path = tmp_dir / "tasks.jsonl"
        out_jsonl = tmp_dir / "out.jsonl"

        meta: dict[str, tuple[tuple[int, int], Optional[Box], Optional[Path]]] = {}
        blank_pages: set[str] = set()
        n_tasks = 0

        with PageSource(input_path, page_range=page_range, dpi=dpi) as source:
            refs = list(source.refs)
            with tasks_path.open("w", encoding="utf-8") as fp:
                for pos, ref in enumerate(refs):
                    img = source.load(ref)
                    orig_size = img.size
                    scaled, crop_box = prepare_page(img, auto_crop)
                    pid = f"p{pos}"
                    if scaled is None:
                        blank_pages.add(pid)
                        meta[pid] = (orig_size, None, None)
                    else:
                        img_path = img_dir / f"{pid}.png"
                        scaled.save(img_path, format="PNG", compress_level=1)
                        meta[pid] = (orig_size, crop_box, img_path)
                        fp.write(json.dumps({"page_id": pid, "image_path": str(img_path)}) + "\n")
                        n_tasks += 1

        records: dict[str, dict] = {}
        metal_patched = False
        if n_tasks > 0:
            cmd = [
                str(binary),
                "--model", str(model_path),
                "--mmproj", str(mmproj_path),
                "--tasks", str(tasks_path),
                "--output", str(out_jsonl),
                "--prompt", prompt,
                "--slots", str(profile.slots),
                "--ctx", str(profile.ctx_size),
                "--batch", str(profile.batch_size),
                "--ubatch", str(profile.ubatch_size),
                "--mtmd-batch-max-tokens", str(profile.mtmd_batch_max_tokens),
                "--max-tokens", str(preset.max_tokens_full_page),
            ]
            if profile.q8_kv:
                cmd.append("--q8-kv")
            if verbose:
                cmd.append("--verbose")

            env = dict(os.environ)
            env["MallocLargeCache"] = "0"
            if use_metal_patch and stage_lib is not None:
                env["DYLD_LIBRARY_PATH"] = str(stage_lib)
                metal_patched = True
            else:
                env.pop("DYLD_LIBRARY_PATH", None)

            res = subprocess.run(cmd, env=env, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"datalab-infer-native failed with exit code {res.returncode}")

            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    records[rec["page_id"]] = rec

        by_name: dict[str, list[dict]] = {}
        total_tokens = 0
        for pos, ref in enumerate(refs):
            pid = f"p{pos}"
            orig_size, crop_box, img_path = meta[pid]
            if pid in blank_pages:
                page_dict = make_page([], orig_size)
            else:
                rec = records[pid]
                total_tokens += int(rec.get("tokens", 0))
                raw = rec["raw"]
                fr = rec.get("finish_reason", "stop")
                region = region_size(crop_box, orig_size)
                with Image.open(img_path) as sent:
                    page_dict = build_full_page(raw, fr, region, sent)
                if page_dict is None:
                    parsed = parse_full_page(raw)
                    blocks = [
                        make_block(b.bbox, region, b.label, idx, clean_html(b.html), 1.0)
                        for idx, b in enumerate(parsed)
                    ]
                    page_dict = make_page(blocks, region)
                remap_page_bboxes(page_dict, crop_box, orig_size)
            page_dict["page"] = (ref.index + 1) if ref.index is not None else (pos + 1)
            by_name.setdefault(ref.name, []).append(page_dict)

        written: list[Path] = []
        for stem, pages_list in by_name.items():
            res_dir = output_dir / stem
            res_dir.mkdir(parents=True, exist_ok=True)
            res_path = res_dir / "results.json"
            res_path.write_text(json.dumps({stem: pages_list}, ensure_ascii=False), encoding="utf-8")
            written.append(res_path)

    elapsed = time.monotonic() - t0
    return {
        "backend": "native",
        "metal_patched": metal_patched,
        "profile": profile.name,
        "pages": len(refs),
        "tokens": total_tokens,
        "elapsed_s": round(elapsed, 3),
        "s_per_page": round(elapsed / max(1, len(refs)), 3),
        "errors": [],
        "outputs": [str(p) for p in written],
    }
