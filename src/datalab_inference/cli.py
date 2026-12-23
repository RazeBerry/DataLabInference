"""Unified CLI for DataLabInference (`datalab-infer`)."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

from . import __version__
from .native_backend import run_native_backend
from .pages import parse_page_range
from .presets import DEFAULT_PRESET, MODEL_PRESETS, RUNTIME_PROFILES, resolve_model_paths
from .server_backend import repo_root, run_server_backend


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="datalab-infer",
        description="Unified fast, low-RAM Apple Silicon inference engine for Datalab / Surya OCR GGUFs.",
    )
    ap.add_argument("input", nargs="?", type=Path, help="PDF file, image file, or folder of images")
    ap.add_argument("-o", "--output-dir", "--output_dir", dest="output_dir", type=Path, default=Path("out"))
    ap.add_argument("--page-range", "--page_range", dest="page_range", help="0-based pages, e.g. 0-23 or 0,2,5-9")
    ap.add_argument(
        "--backend",
        choices=("server", "native"),
        default="server",
        help="Execution backend: 'server' (default, managed patched llama-server + streaming) or 'native' (zero-HTTP C++)",
    )
    ap.add_argument(
        "--profile",
        choices=tuple(RUNTIME_PROFILES),
        default="balanced",
        help="RAM/throughput preset (default: balanced)",
    )
    ap.add_argument(
        "--preset",
        choices=tuple(MODEL_PRESETS),
        default=DEFAULT_PRESET,
        help="Model preset (default: metal4-q8, official Q8_0 quantized Surya 2.5 weights)",
    )
    ap.add_argument("--model", type=Path, help="Override path to text GGUF")
    ap.add_argument("--mmproj", type=Path, help="Override path to multimodal projector GGUF")
    ap.add_argument("--prompt", help="Override full-page OCR prompt")
    ap.add_argument("--dpi", type=int, default=192, help="PDF render DPI (default: 192)")
    ap.add_argument(
        "--auto-crop",
        action="store_true",
        help="Trim blank page margins before inference when that saves at least 15%% of the page area "
        "(output coordinates stay in full-page pixels)",
    )
    ap.add_argument("--slots", type=int, help="Override concurrent slot count")
    ap.add_argument("--ctx-size", type=int, help="Override unified KV context size")
    ap.add_argument("--q8-kv", action="store_true", help="Force Q8_0 KV cache quantization")
    ap.add_argument("--url", help="Attach to an already-running OpenAI-compatible llama-server URL (--backend server)")
    ap.add_argument("--no-metal-patch", action="store_true", help="Run against stock ggml instead of patched Metal4 kernels")
    ap.add_argument("--build-metal", action="store_true", help="Build isolated ggml-metal patch + native binaries and exit")
    ap.add_argument("--ggml-tarball", type=Path, help="Optional local ggml-v1.2.0.tar.gz for --build-metal (offline build)")
    ap.add_argument("--verbose", action="store_true", help="Verbose engine logging")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.build_metal:
        script = repo_root() / "scripts" / "build_metal.sh"
        cmd = ["/bin/bash", str(script)]
        if args.ggml_tarball:
            cmd.extend(["--ggml-tarball", str(args.ggml_tarball)])
        return subprocess.run(cmd).returncode

    if args.input is None:
        ap.error("input path is required (or pass --build-metal)")
    if not args.input.exists():
        ap.error(f"input path does not exist: {args.input}")

    profile = RUNTIME_PROFILES[args.profile]
    if args.slots is not None:
        # Extra slots get the profile's KV budget per slot, so they do not run the shared context out of cells.
        ctx_size = max(profile.ctx_size, profile.ctx_size // profile.slots * args.slots)
        profile = replace(profile, slots=args.slots, client_workers=args.slots + 2, ctx_size=ctx_size)
    if args.ctx_size is not None:
        profile = replace(profile, ctx_size=args.ctx_size)
    if args.q8_kv:
        profile = replace(profile, q8_kv=True)

    pages = parse_page_range(args.page_range)
    use_patch = not args.no_metal_patch

    if args.backend == "server" and args.url:
        preset = MODEL_PRESETS[args.preset]
        summary = run_server_backend(
            input_path=args.input,
            output_dir=args.output_dir,
            preset=preset,
            profile=profile,
            page_range=pages,
            dpi=args.dpi,
            prompt_override=args.prompt,
            server_url=args.url,
            use_metal_patch=use_patch,
            auto_crop=args.auto_crop,
        )
    else:
        preset, model_path, mmproj_path = resolve_model_paths(args.preset, args.model, args.mmproj)
        if args.backend == "server":
            summary = run_server_backend(
                input_path=args.input,
                output_dir=args.output_dir,
                preset=preset,
                profile=profile,
                model_path=model_path,
                mmproj_path=mmproj_path,
                page_range=pages,
                dpi=args.dpi,
                prompt_override=args.prompt,
                use_metal_patch=use_patch,
                auto_crop=args.auto_crop,
            )
        else:
            summary = run_native_backend(
                input_path=args.input,
                output_dir=args.output_dir,
                preset=preset,
                profile=profile,
                model_path=model_path,
                mmproj_path=mmproj_path,
                page_range=pages,
                dpi=args.dpi,
                prompt_override=args.prompt,
                use_metal_patch=use_patch,
                auto_crop=args.auto_crop,
                verbose=args.verbose,
            )

    print(json.dumps(summary, indent=2))
    return 1 if summary.get("errors") else 0


if __name__ == "__main__":
    raise SystemExit(main())
