"""Surya 2.5 output parser & page assembler (torch-free).

Uses installed surya.inference.parsers (via torch-free package shim) when available for 100%
compact/merged-table parity, and falls back to a built-in zero-dependency parser otherwise.
"""
from __future__ import annotations

import logging
import math
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from .pages import detect_repeat_token, is_blank_region

END_MARKERS = ("<|im_end!>", "<|im_end|>", "<|endoftext|>")
DEFAULT_TEXT_LABELS = {
    "Text", "Text-inline-math", "Section-header", "Title", "Caption",
    "Footnote", "List-item", "Page-header", "Page-footer", "Handwriting",
}
DEFAULT_SKIP_LABELS = {"Picture", "Figure"}


@dataclass
class ParsedBlock:
    label: str
    bbox: tuple[float, float, float, float]
    html: str
    truncated: bool = False


def strip_end_marker(text: str) -> str:
    stripped = text.rstrip()
    for marker in END_MARKERS:
        if stripped.endswith(marker):
            return stripped[: -len(marker)].rstrip()
    return text


def _load_surya_parsers():
    """Import surya.inference.parsers without executing surya/__init__.py (which pulls in torch)."""
    try:
        import importlib.util

        spec = importlib.util.find_spec("surya")
        if spec is None or not spec.origin:
            return None
        root = Path(spec.origin).parent
        for name in ("surya", "surya.inference", "surya.layout"):
            if name not in sys.modules:
                pkg = types.ModuleType(name)
                pkg.__path__ = [str(root if name == "surya" else root / name.split(".")[1])]
                sys.modules[name] = pkg
        if "surya.logging" not in sys.modules:
            shim = types.ModuleType("surya.logging")
            shim.get_logger = lambda: logging.getLogger("datalab_inference.surya")
            sys.modules["surya.logging"] = shim

        from surya.inference.parsers import clean_block_html, denorm_bbox, parse_full_page_html, parse_layout
        from surya.inference.prompts import SKIP_OCR_LABELS
        from surya.layout.label import LAYOUT_PRED_RELABEL, TEXT_LABELS

        return {
            "clean_block_html": clean_block_html,
            "denorm_bbox": denorm_bbox,
            "parse_full_page_html": parse_full_page_html,
            "parse_layout": parse_layout,
            "relabel": LAYOUT_PRED_RELABEL,
            "text_labels": set(TEXT_LABELS),
            "skip_labels": {LAYOUT_PRED_RELABEL.get(lbl, lbl) for lbl in SKIP_OCR_LABELS},
        }
    except Exception:
        return None


_SURYA = _load_surya_parsers()

_COMPACT_HDR_RE = re.compile(r"<\|([A-Za-z-]+)\|><\|(\d+)\|><\|(\d+)\|><\|(\d+)\|><\|(\d+)\|>")
_DIV_HDR_RE = re.compile(
    r'<div\s+[^>]*data-label="([^"]+)"[^>]*data-bbox="([^"]+)"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)


def parse_full_page(raw: str) -> list[ParsedBlock]:
    if _SURYA is not None:
        return [
            ParsedBlock(label=b.label, bbox=tuple(b.bbox), html=b.html, truncated=bool(b.truncated))
            for b in _SURYA["parse_full_page_html"](raw)
        ]

    # Standalone zero-dependency parser supporting both Surya 2.5 compact headers and standard divs
    cleaned = raw.strip()
    if "<|" in cleaned:
        matches = list(_COMPACT_HDR_RE.finditer(cleaned))
        if matches:
            blocks: list[ParsedBlock] = []
            for idx, m in enumerate(matches):
                start = m.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
                label = m.group(1)
                bbox = (float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
                blocks.append(ParsedBlock(label=label, bbox=bbox, html=cleaned[start:end].strip()))
            return blocks

    blocks = []
    for m in _DIV_HDR_RE.finditer(cleaned):
        parts = [float(x) for x in m.group(2).split()]
        if len(parts) == 4:
            blocks.append(ParsedBlock(label=m.group(1), bbox=tuple(parts), html=m.group(3).strip()))
    return blocks


def clean_html(html: str) -> str:
    if _SURYA is not None:
        return _SURYA["clean_block_html"](html)
    return html.strip()


def denorm_bbox(bbox: tuple[float, float, float, float], w: int, h: int) -> tuple[float, float, float, float]:
    if _SURYA is not None:
        return tuple(float(v) for v in _SURYA["denorm_bbox"](bbox, w, h))
    x0, y0, x1, y1 = bbox
    return (x0 / 1000.0 * w, y0 / 1000.0 * h, x1 / 1000.0 * w, y1 / 1000.0 * h)


def _crop_box(bbox: list[float], size: tuple[int, int], pad: int = 4) -> Optional[tuple[int, int, int, int]]:
    x0, y0 = max(0, int(bbox[0]) - pad), max(0, int(bbox[1]) - pad)
    x1, y1 = min(size[0], int(bbox[2]) + pad), min(size[1], int(bbox[3]) + pad)
    return None if x1 <= x0 or y1 <= y0 else (x0, y0, x1, y1)


def make_block(
    bbox: tuple[float, float, float, float],
    size: tuple[int, int],
    raw_label: str,
    order: int,
    html: str,
    confidence: float = 1.0,
    **flags,
) -> dict:
    x0, y0, x1, y1 = denorm_bbox(bbox, size[0], size[1])
    relabel = _SURYA["relabel"] if _SURYA is not None else {}
    skip_labels = _SURYA["skip_labels"] if _SURYA is not None else DEFAULT_SKIP_LABELS
    label = relabel.get(raw_label, raw_label)
    return {
        "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "confidence": confidence,
        "label": label,
        "raw_label": raw_label,
        "reading_order": order,
        "html": html,
        "bbox": [x0, y0, x1, y1],
        "skipped": label in skip_labels,
        "error": False,
        **flags,
    }


def make_page(blocks: list[dict], size: tuple[int, int]) -> dict:
    w, h = float(size[0]), float(size[1])
    return {"blocks": blocks, "text_lines": blocks, "image_bbox": [0.0, 0.0, w, h]}


def build_full_page(
    raw: str,
    finish_reason: Optional[str],
    size: tuple[int, int],
    sent: Image.Image,
    confidence: float = 1.0,
) -> Optional[dict]:
    """Assemble a Surya-compatible page dict, or return None if unusable (signals retry/fallback)."""
    if finish_reason in ("length", "loop"):
        return None
    if not raw:
        return make_page([], size) if is_blank_region(sent) else None
    if detect_repeat_token(raw):
        return None
    try:
        parsed = parse_full_page(raw)
    except Exception:
        return None
    if not parsed and not is_blank_region(sent):
        return None
    if parsed and parsed[-1].truncated and finish_reason != "stop":
        return None

    text_labels = _SURYA["text_labels"] if _SURYA is not None else DEFAULT_TEXT_LABELS
    sx, sy = sent.width / size[0], sent.height / size[1]
    blocks: list[dict] = []
    for order, item in enumerate(parsed):
        block = make_block(item.bbox, size, item.label, order, item.html, confidence)
        if block["skipped"]:
            block["html"] = ""
        elif block["label"] in text_labels:
            box = _crop_box(block["bbox"], size)
            if box is None or is_blank_region(
                sent.crop((int(box[0] * sx), int(box[1] * sy), math.ceil(box[2] * sx), math.ceil(box[3] * sy)))
            ):
                continue
        blocks.append(block)
    return make_page(blocks, size)
