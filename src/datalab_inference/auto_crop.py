"""Conservative whitespace-margin trimming for page scans (Pillow only).

The background is whatever tone the page's own outer border has, and everything that differs from it
is content. Anything unusual at an edge (a bleeding photo, a stain, a tight text block) therefore
counts as content and stops the crop there; the failure mode is "crops less", not "cuts text".
"""
from __future__ import annotations

from typing import Optional

from PIL import Image, ImageFilter, ImageOps

Box = tuple[int, int, int, int]

_CELL = 4  # px per cell of the reduced ink map
_MIN_INK = 35  # of 255, averaged over 3x3 cells: 20 inked px of 144. A 2x11 px stroke passes, two 3 px specks do not
_RIM = 3 * _CELL  # px; the box can overshoot its content by two cells
_MIN_SIDE = 448  # px; smaller crops would be scaled back up to the model's minimum input size


def _border_tone(grey: Image.Image) -> tuple[int, int]:
    """Median tone of the outer 2% of the page, and how far from it a pixel must be to count as ink."""
    w, h = grey.size
    t = max(4, round(min(w, h) * 0.02))
    hist = [0] * 256
    for strip in ((0, 0, w, t), (0, h - t, w, h), (0, 0, t, h), (w - t, 0, w, h)):
        for tone, count in enumerate(grey.crop(strip).histogram()):
            hist[tone] += count

    def percentile(q: float) -> int:
        need, seen = q * sum(hist), 0
        for tone, count in enumerate(hist):
            seen += count
            if seen >= need:
                return tone
        return 255

    median = percentile(0.5)
    spread = max(median - percentile(0.1), percentile(0.9) - median)
    return median, min(40, max(24, 2 * spread))


def _content_box(grey: Image.Image) -> Optional[Box]:
    """Bounding box of everything that differs from the border tone, ignoring isolated specks."""
    tone, delta = _border_tone(grey)
    ink = grey.point([255 if abs(v - tone) > delta else 0 for v in range(256)])
    # The one-cell frame stops the blur from repeating specks that sit on the image edge.
    density = ImageOps.expand(ink.reduce(_CELL), 1).filter(ImageFilter.BoxBlur(1))
    cells = density.point([255 if v >= _MIN_INK else 0 for v in range(256)]).getbbox()
    if cells is None:
        return None
    x0, y0, x1, y1 = ((c - 1) * _CELL for c in cells)
    return max(0, x0), max(0, y0), min(x1, grey.width), min(y1, grey.height)


def _grow(lo: int, hi: int, pad: int, limit: int) -> tuple[int, int]:
    """Pad an interval, widen it to _MIN_SIDE, and keep it inside [0, limit]."""
    pad = max(pad, (_MIN_SIDE - (hi - lo) + 1) // 2)
    lo, hi = lo - pad, hi + pad
    if lo < 0:
        lo, hi = 0, max(hi, _MIN_SIDE)
    if hi > limit:
        lo, hi = min(lo, limit - _MIN_SIDE), limit
    return max(0, lo), min(limit, hi)


def find_crop_box(
    img: Image.Image, pad_frac: float = 0.04, min_pad: int = 32, min_savings: float = 0.15
) -> Optional[Box]:
    """Padded content box in pixels, or None when the page is empty or cropping saves too little area."""
    w, h = img.size
    grey = img if img.mode == "L" else img.convert("L")
    box = _content_box(grey)
    if box is None:
        return None
    if min(region_size(box, img.size)) >= _MIN_SIDE:
        # Step inside the rim of background that comes with the box.
        x0, y0, x1, y1 = box[0] + _RIM, box[1] + _RIM, box[2] - _RIM, box[3] - _RIM
        sheet = grey.crop((x0, y0, x1, y1))
        if _border_tone(sheet)[0] > _border_tone(grey)[0]:
            # Dark surround: the first box is the lighter sheet of paper, so look for the content on it.
            inner = _content_box(sheet)
            if inner is not None:
                box = (x0 + inner[0], y0 + inner[1], x0 + inner[2], y0 + inner[3])

    x0, x1 = _grow(box[0], box[2], max(min_pad, round(w * pad_frac)), w)
    y0, y1 = _grow(box[1], box[3], max(min_pad, round(h * pad_frac)), h)
    if (x1 - x0) * (y1 - y0) > (1 - min_savings) * w * h:
        return None
    return x0, y0, x1, y1


def auto_crop_margins(img: Image.Image, **options) -> tuple[Image.Image, Optional[Box]]:
    """Return (cropped image, crop box), or (img, None) unchanged. Pixels are never resampled."""
    box = find_crop_box(img, **options)
    return (img, None) if box is None else (img.crop(box), box)


def region_size(crop_box: Optional[Box], orig_size: tuple[int, int]) -> tuple[int, int]:
    """Full-page-pixel size of the area the model saw."""
    return orig_size if crop_box is None else (crop_box[2] - crop_box[0], crop_box[3] - crop_box[1])


def remap_page_bboxes(page: dict, crop_box: Optional[Box], orig_size: tuple[int, int]) -> dict:
    """Shift a page dict built in crop pixels back to full-page pixels, in place."""
    if crop_box is None:
        return page
    dx, dy = crop_box[0], crop_box[1]
    # "blocks" and "text_lines" may be the same list, or share block objects: move each block once.
    blocks = {id(b): b for key in ("blocks", "text_lines") for b in page.get(key) or []}
    for block in blocks.values():
        x0, y0, x1, y1 = block["bbox"]
        block["bbox"] = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        block["polygon"] = [[x + dx, y + dy] for x, y in block["polygon"]]
    page["image_bbox"] = [0.0, 0.0, float(orig_size[0]), float(orig_size[1])]
    return page
