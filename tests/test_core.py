"""Fast unit tests for DataLabInference core modules (zero GPU / zero model weights)."""
from __future__ import annotations

from PIL import Image

from datalab_inference.cli import build_parser
from datalab_inference.pages import (
    detect_repeat_token,
    is_blank_region,
    is_runaway,
    parse_page_range,
    scale_to_fit,
    single_channel_if_grey,
)
from datalab_inference.parser import parse_full_page, strip_end_marker
from datalab_inference.presets import DEFAULT_PRESET, MODEL_PRESETS, RUNTIME_PROFILES


def test_parse_page_range():
    assert parse_page_range("0-3,7,9-10") == [0, 1, 2, 3, 7, 9, 10]
    assert parse_page_range(None) is None


def test_scale_to_fit_grid_alignment():
    img = Image.new("RGB", (2400, 3200), (128, 128, 128))
    out = scale_to_fit(img)
    assert out.width % 28 == 0
    assert out.height % 28 == 0
    assert out.width * out.height <= 3072 * 2048


def test_blank_and_grey_detection():
    white = Image.new("RGB", (256, 256), (255, 255, 255))
    assert is_blank_region(white)
    assert single_channel_if_grey(white).mode == "L"

    colored = Image.new("RGB", (256, 256), (20, 180, 90))
    assert single_channel_if_grey(colored).mode == "RGB"


def test_runaway_and_repeat_detectors():
    loop = "abcde " * 150
    assert is_runaway(loop)
    assert detect_repeat_token(loop)
    normal = "Annual statement as of December 31: Assets 353,223; Buildings 602,000."
    assert not is_runaway(normal)
    assert not detect_repeat_token(normal)


def test_compact_and_div_parser():
    compact = "<|Page-Header|><|85|><|29|><|140|><|46|>104<|Text|><|84|><|60|><|947|><|114|><p>Hello</p><|im_end|>"
    blocks = parse_full_page(strip_end_marker(compact))
    assert len(blocks) == 2
    assert blocks[0].label == "Page-Header"
    assert blocks[0].bbox == (85.0, 29.0, 140.0, 46.0)
    assert "104" in blocks[0].html
    assert blocks[1].label == "Text"
    assert "Hello" in blocks[1].html


def test_cli_defaults_and_presets():
    ap = build_parser()
    args = ap.parse_args(["doc.pdf"])
    assert args.backend == "server"
    assert args.profile == "balanced"
    assert args.preset == DEFAULT_PRESET == "metal4-q8"
    assert args.preset in MODEL_PRESETS
    assert MODEL_PRESETS[DEFAULT_PRESET].gguf_file == "surya-2.5-Q8_0.gguf"
    assert args.profile in RUNTIME_PROFILES
    args_native = ap.parse_args(["doc.pdf", "--backend", "native", "--profile", "low-ram"])
    assert args_native.backend == "native"
    assert args_native.profile == "low-ram"
