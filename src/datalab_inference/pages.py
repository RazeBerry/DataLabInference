"""Torch-free PDF/image page streaming, scaling, greyscale compaction, and blank/runaway checks."""
from __future__ import annotations

import io
import logging
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageChops, UnidentifiedImageError

from .auto_crop import Box, auto_crop_margins

log = logging.getLogger("datalab_inference.pages")

DPI = 192
REOPEN_PDF_EVERY = 16
RUNAWAY_SPAN = 600
_MAX_PERIOD = 250


def parse_page_range(spec: Optional[str], total: Optional[int] = None) -> Optional[list[int]]:
    if spec is None:
        return None
    pages: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid page range {part!r}")
            pages.extend(range(lo, hi + 1))
        else:
            pages.append(int(part))
    if total is not None and not all(0 <= p < total for p in pages):
        raise ValueError(f"Page range {spec!r} outside 0-{total - 1}")
    return pages


def scale_to_fit(
    img: Image.Image,
    max_size: Tuple[int, int] = (3072, 2048),
    min_size: Tuple[int, int] = (1792, 28),
    grid_size: int = 28,
) -> Image.Image:
    """Match Surya 0.23.0 image scaling onto the 28px grid without importing torch."""
    width, height = img.size
    if width <= 0 or height <= 0:
        return img

    original_ar = width / height
    current_pixels = width * height
    max_pixels = max_size[0] * max_size[1]
    min_pixels = min_size[0] * min_size[1]

    scale = 1.0
    if current_pixels > max_pixels:
        scale = (max_pixels / current_pixels) ** 0.5
    elif current_pixels < min_pixels:
        scale = (min_pixels / current_pixels) ** 0.5

    w_blocks = max(1, round((width * scale) / grid_size))
    h_blocks = max(1, round((height * scale) / grid_size))

    while (w_blocks * h_blocks * grid_size * grid_size) > max_pixels:
        if w_blocks == 1 and h_blocks == 1:
            break
        if w_blocks == 1:
            h_blocks -= 1
            continue
        if h_blocks == 1:
            w_blocks -= 1
            continue
        if abs(((w_blocks - 1) / h_blocks) - original_ar) < abs((w_blocks / (h_blocks - 1)) - original_ar):
            w_blocks -= 1
        else:
            h_blocks -= 1

    new_width = w_blocks * grid_size
    new_height = h_blocks * grid_size
    if (new_width, new_height) == (width, height):
        return img
    return img.resize((new_width, new_height), resample=Image.Resampling.LANCZOS)


def detect_repeat_token(
    text: str,
    base_max_repeats: int = 4,
    window_size: int = 500,
    cut_from_end: int = 0,
    scaling_factor: float = 3.0,
) -> bool:
    if cut_from_end > 0:
        text = text[:-cut_from_end]
    for seq_len in range(1, window_size // 2 + 1):
        cand = text[-seq_len:]
        max_repeats = int(base_max_repeats * (1 + scaling_factor / seq_len))
        count = 0
        pos = len(text) - seq_len
        if pos < 0:
            continue
        while pos >= 0 and text[pos : pos + seq_len] == cand:
            count += 1
            pos -= seq_len
        if count > max_repeats:
            return True
    return False


def is_runaway(tail: str) -> bool:
    """True when `tail` ends in a loop spanning RUNAWAY_SPAN characters."""
    for period in range(1, _MAX_PERIOD + 1):
        repeats = max(math.ceil(RUNAWAY_SPAN / period), int(4 * (1 + 3 / period)) + 1)
        if tail.endswith(tail[-period:] * repeats):
            return True
    return False


def is_blank_region(image: Image.Image) -> bool:
    """Fast exact-integer blank page/region check using C PIL histograms."""
    n = image.width * image.height
    if n == 0:
        return False
    counts = image.histogram()
    channels = [counts[i : i + 256] for i in range(0, len(counts), 256)]
    if min(sum(c[245:]) for c in channels) / n > 0.99:
        darkest = image
        if len(channels) > 1:
            r, g, b = image.split()
            darkest = ImageChops.darker(ImageChops.darker(r, g), b)
        if sum(darkest.histogram()[245:]) / n > 0.99:
            return True
    return all(
        n * sum(v * v * k for v, k in enumerate(c)) - sum(v * k for v, k in enumerate(c)) ** 2 < 64 * n * n
        for c in channels
    )


def single_channel_if_grey(image: Image.Image) -> Image.Image:
    """Compact grayscale RGB scans into 'L' (1/3 RAM, smaller PNG, identical server decode)."""
    if image.mode == "L":
        return image
    if image.mode != "RGB":
        image = image.convert("RGB")
    for y in range(0, image.height, 128):
        r, g, b = image.crop((0, y, image.width, min(y + 128, image.height))).split()
        if ImageChops.difference(r, g).getbbox() or ImageChops.difference(r, b).getbbox():
            return image
    return image.getchannel(0)


def prepare_page(img: Image.Image, auto_crop: bool = False) -> tuple[Optional[Image.Image], Optional[Box]]:
    """Return (image to send, crop box). The image is None for a blank page, the box None when uncropped."""
    full_area, box = img.width * img.height, None
    if auto_crop and not is_blank_region(img):
        img, box = auto_crop_margins(img)
    # A crop gets only its share of the page's pixel budget, so it keeps the whole page's scale and
    # the trimmed area is saved as vision tokens instead of being spent on enlarging the rest.
    share = img.width * img.height / full_area
    scaled = scale_to_fit(img, max_size=(round(3072 * share), 2048))
    return (None if is_blank_region(scaled) else scaled), box


def encode_png(image: Image.Image, level: int = 1) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=level)
    return buf.getvalue()


@dataclass(frozen=True)
class PageRef:
    key: str
    name: str
    path: Path
    index: Optional[int] = None


def _stamp(path: Path) -> str:
    st = path.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


class PageSource:
    """Bounded-RAM PDF/image reader that periodically reopens pdfium handles to avoid 360+ MB cache leaks."""

    def __init__(
        self,
        path: Path,
        page_range: Optional[list[int]] = None,
        dpi: int = DPI,
        reopen_every: int = REOPEN_PDF_EVERY,
    ):
        self._lock = threading.Lock()
        self._pdf = None
        self.dpi = dpi
        self.reopen_every = reopen_every
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))
            self.refs = [self._image_ref(p) for p in files if self._is_image(p)]
        elif path.suffix.lower() == ".pdf":
            self._pdf_path, self._pdf_stamp = path, _stamp(path)
            self._open_pdf()
            total = len(self._pdf)
            wanted = page_range if page_range is not None else list(range(total))
            if not all(0 <= i < total for i in wanted):
                self.close()
                raise ValueError(f"Page range outside 0-{total - 1}")
            name = path.name.split(".")[0]
            self.refs = [PageRef(f"{i}@{path.name}:{self._pdf_stamp}", name, path, i) for i in wanted]
        else:
            self.refs = [self._image_ref(path)]

    def __enter__(self) -> "PageSource":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            if self._pdf is not None:
                self._pdf.close()
                self._pdf = None

    @staticmethod
    def _image_ref(path: Path) -> PageRef:
        return PageRef(f"{path.name}:{_stamp(path)}", path.name.split(".")[0], path)

    @staticmethod
    def _is_image(path: Path) -> bool:
        if path.suffix.lower() == ".pdf":
            raise ValueError(f"PDF inside an image folder is not supported: {path}")
        try:
            Image.open(path).close()
            return True
        except UnidentifiedImageError:
            log.warning("Skipping non-image file: %s", path)
            return False

    def _open_pdf(self) -> None:
        import pypdfium2

        self._pdf = pypdfium2.PdfDocument(self._pdf_path)
        self._rendered = 0

    def load(self, ref: PageRef) -> Image.Image:
        if ref.index is None:
            return single_channel_if_grey(Image.open(ref.path))
        with self._lock:
            if self.reopen_every and self._rendered >= self.reopen_every:
                self._pdf.close()
                if _stamp(self._pdf_path) != self._pdf_stamp:
                    raise ValueError(f"{self._pdf_path} changed during the run")
                self._open_pdf()
            self._rendered += 1
            page = self._pdf[ref.index]
            try:
                bitmap = page.render(scale=self.dpi / 72, draw_annots=False)
                try:
                    image = bitmap.to_pil()
                finally:
                    bitmap.close()
            finally:
                page.close()
        return single_channel_if_grey(image)
