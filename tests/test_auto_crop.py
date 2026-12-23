"""Tests for --auto-crop: margin detection, coordinate remapping, and both backends (no GPU, no weights)."""
from __future__ import annotations

import functools
import json
import random
import sys

import pytest
from PIL import Image, ImageChops, ImageDraw

from datalab_inference import cli, native_backend, server_backend
from datalab_inference.auto_crop import auto_crop_margins, find_crop_box, region_size, remap_page_bboxes
from datalab_inference.pages import prepare_page, scale_to_fit
from datalab_inference.parser import make_block, make_page

A4 = (1588, 2246)  # A4 at 192 dpi


@functools.lru_cache(maxsize=None)
def grain(noise: float) -> Image.Image:
    return Image.effect_noise((2200, 2600), noise).point(lambda v: 255 - min(255, abs(v - 128)))


def paper(size=A4, tone=255, noise=0.0) -> Image.Image:
    img = Image.new("L", size, tone)
    if noise:
        img = ImageChops.multiply(img, grain(noise).crop((0, 0, *size)))
    return img


def write_text(img, box, ink=30, seed=0) -> tuple[int, int, int, int]:
    """Fill `box` with word-like strokes and return the exact extent of the ink."""
    rnd, draw = random.Random(seed), ImageDraw.Draw(img)
    mask = Image.new("1", img.size)
    mdraw = ImageDraw.Draw(mask)
    x0, y0, x1, y1 = box
    for y in range(y0, max(y0 + 1, y1 - 16), 26):
        x = x0
        while x < x1 - 12:
            glyph = (x, y, x + rnd.randint(2, 9), y + 16)
            draw.rectangle(glyph, fill=ink)
            mdraw.rectangle(glyph, fill=1)
            x += rnd.choice((13, 13, 13, 26))
    return mask.getbbox()


def add_specks(img, n, max_px, seed=0) -> None:
    rnd, draw = random.Random(seed), ImageDraw.Draw(img)
    for _ in range(n):
        x, y, d = rnd.randrange(img.width), rnd.randrange(img.height), rnd.randint(1, max_px) - 1
        draw.rectangle((x, y, x + d, y + d), fill=0)


def contains(outer, inner, margin=0, size=A4) -> bool:
    return (
        outer[0] <= max(0, inner[0] - margin) and outer[1] <= max(0, inner[1] - margin)
        and outer[2] >= min(size[0], inner[2] + margin) and outer[3] >= min(size[1], inner[3] + margin)
    )


def saved(box, size=A4) -> float:
    w, h = region_size(box, size)
    return 1 - w * h / (size[0] * size[1])


# --- detection -------------------------------------------------------------------------------------


@pytest.mark.parametrize("tone,noise", [(255, 0), (236, 6), (205, 10), (170, 8)])
def test_wide_margins_are_trimmed_to_padded_content(tone, noise):
    img = paper(tone=tone, noise=noise)
    ink = write_text(img, (420, 500, 1170, 1650))
    cropped, box = auto_crop_margins(img)
    assert contains(box, ink, margin=60)
    assert saved(box) > 0.5
    assert cropped.size == region_size(box, A4)
    assert ImageChops.difference(cropped, img.crop(box)).getbbox() is None  # untouched pixels


def test_colour_pages():
    img = Image.merge("RGB", (paper(tone=244), paper(tone=232), paper(tone=205)))
    ImageDraw.Draw(img).rectangle((500, 700, 1000, 1500), fill=(150, 40, 40))
    _, box = auto_crop_margins(img)
    assert contains(box, (500, 700, 1000, 1500), margin=60) and saved(box) > 0.5


def test_dark_surround_is_removed():
    img = paper(tone=18, noise=4)
    sheet = paper((1100, 1700), tone=225, noise=6)
    ink = write_text(sheet, (220, 300, 880, 1300))
    img.paste(sheet, (250, 270))
    box = find_crop_box(img)
    assert contains(box, (ink[0] + 250, ink[1] + 270, ink[2] + 250, ink[3] + 270), margin=50)
    assert contains((250, 270, 1350, 1970), box)  # nothing of the surround is left


@pytest.mark.parametrize("angle", [-2.0, 0.7, 3.0])
def test_skewed_sheet_on_dark_surround_keeps_all_text(angle):
    sheet, marks = paper((1100, 1700), tone=225), Image.new("L", (1100, 1700), 0)
    ink = write_text(sheet, (160, 200, 940, 1500))
    marks.paste(255, ink)
    img, where = paper(tone=18), Image.new("L", A4, 0)
    turned = sheet.rotate(angle, expand=True, fillcolor=18)
    img.paste(turned, (200, 230))
    where.paste(marks.rotate(angle, expand=True), (200, 230))
    box = find_crop_box(img)
    assert contains(box, where.getbbox())
    assert saved(box) > 0.2


@pytest.mark.parametrize("seed", range(4))
def test_specks_do_not_hold_the_margins_open(seed):
    clean = paper(tone=240, noise=5)
    ink = write_text(clean, (420, 500, 1170, 1650))
    dusty = clean.copy()
    add_specks(dusty, 400, max_px=3, seed=seed)
    a, b = find_crop_box(clean), find_crop_box(dusty)
    assert contains(b, ink, margin=60)
    assert max(abs(p - q) for p, q in zip(a, b)) <= 8


@pytest.mark.parametrize("mark", [
    (780, 2100, 783, 2111),    # a lone "1" in 6 pt type
    (300, 120, 1300, 121),     # hairline rule
    (1500, 1100, 1512, 1118),  # single marginal digit
])
def test_small_isolated_content_is_kept(mark):
    img = paper(tone=240, noise=5)
    write_text(img, (420, 700, 1170, 1500))
    ImageDraw.Draw(img).rectangle(mark, fill=40)
    assert contains(find_crop_box(img) or (0, 0, *A4), mark, margin=30)


def test_faint_text_is_kept():
    img = paper(tone=225, noise=3)
    write_text(img, (500, 900, 1100, 1300))
    faint = write_text(img, (500, 300, 1100, 420), ink=180)
    assert contains(find_crop_box(img), faint, margin=30)


def test_light_text_on_dark_page():
    img = paper(tone=25)
    ink = write_text(img, (420, 700, 1170, 1500), ink=235)
    box = find_crop_box(img)
    assert contains(box, ink, margin=60) and saved(box) > 0.5


def test_photo_bleeding_off_the_page_is_not_cut():
    img = paper()
    img.paste(Image.linear_gradient("L").resize((1588, 900)), (0, 0))
    ink = write_text(img, (500, 1100, 1100, 1500))
    box = find_crop_box(img)
    assert box[:3] == (0, 0, 1588) and contains(box, ink, margin=60)


def test_dark_plate_on_white_page_is_kept_whole():
    img, plate = paper(), (400, 600, 1200, 1500)
    ImageDraw.Draw(img).rectangle(plate, fill=40)
    ImageDraw.Draw(img).ellipse((700, 900, 900, 1200), fill=200)
    assert contains(find_crop_box(img), plate, margin=60)


@pytest.mark.parametrize("content", [(60, 60, 1530, 2190), (110, 110, 1480, 2140)])
def test_tight_page_is_returned_unchanged(content):
    img = paper(tone=240, noise=5)
    write_text(img, content)
    same, box = auto_crop_margins(img)
    assert same is img and box is None


def test_small_savings_are_not_worth_a_crop():
    img = paper()
    ImageDraw.Draw(img).rectangle((64, 90, 1523, 1900), outline=0, width=4)
    box = find_crop_box(img, min_savings=0.0)
    assert 0.05 < saved(box) < 0.15
    assert find_crop_box(img) is None


@pytest.mark.parametrize("tone,noise,specks", [(255, 0, 0), (225, 8, 0), (240, 5, 200), (10, 3, 0)])
def test_blank_page_is_returned_unchanged(tone, noise, specks):
    img = paper(tone=tone, noise=noise)
    add_specks(img, specks, max_px=3)
    assert auto_crop_margins(img) == (img, None)


@pytest.mark.parametrize("at", [(20, 20), (800, 1100), (1540, 2200)])
def test_tiny_content_keeps_a_usable_crop(at):
    img = paper()
    mark = (*at, at[0] + 25, at[1] + 18)
    ImageDraw.Draw(img).rectangle(mark, fill=0)
    box = find_crop_box(img)
    assert contains((0, 0, *A4), box) and contains(box, mark)
    assert min(region_size(box, A4)) >= 448


@pytest.mark.parametrize("size", [(1, 1), (3, 900), (300, 200), (447, 2000)])
def test_small_images_do_not_break(size):
    img = Image.new("L", size, 255)
    img.putpixel((0, 0), 0)
    box = find_crop_box(img)
    assert box is None or contains((0, 0, *size), box, size=size)


def test_text_is_never_cut_on_random_pages():
    for seed in range(60):
        rnd = random.Random(seed)
        size = (rnd.randint(900, 2200), rnd.randint(900, 2600))
        img = paper(size, tone=rnd.randint(170, 255), noise=rnd.choice((0, 4, 9)))
        boxes = []
        for k in range(rnd.randint(1, 4)):
            x, y = rnd.randint(0, size[0] - 120), rnd.randint(0, size[1] - 60)
            area = (x, y, rnd.randint(x + 40, size[0]), rnd.randint(y + 20, size[1]))
            boxes.append(write_text(img, area, ink=rnd.randint(0, 110), seed=seed * 10 + k))
        add_specks(img, rnd.choice((0, 100)), max_px=3, seed=seed)
        box = find_crop_box(img) or (0, 0, *size)
        for ink in boxes:
            assert contains(box, ink, margin=24, size=size), seed


# --- scaling ---------------------------------------------------------------------------------------


def test_without_auto_crop_the_sent_image_is_unchanged():
    for size in (A4, (2600, 3700), (120, 90)):
        img = paper(size)
        write_text(img, (10, 10, size[0] - 10, size[1] - 10))
        sent, box = prepare_page(img)
        assert box is None
        assert sent.size == scale_to_fit(img).size and sent.tobytes() == scale_to_fit(img).tobytes()


@pytest.mark.parametrize("size", [A4, (2600, 3700)])  # below and above the model's pixel cap
def test_crop_keeps_the_full_page_scale(size):
    img = paper(size)
    write_text(img, (size[0] // 4, size[1] // 4, size[0] * 3 // 4, size[1] * 3 // 4))
    full, (sent, box) = scale_to_fit(img), prepare_page(img, auto_crop=True)
    scale = full.width / size[0]
    w, h = region_size(box, size)
    assert sent.width == pytest.approx(w * scale, abs=28) and sent.height == pytest.approx(h * scale, abs=28)
    assert sent.width * sent.height == pytest.approx((1 - saved(box, size)) * full.width * full.height, rel=0.04)


def test_blank_page_is_blank_with_auto_crop():
    img = paper()
    ImageDraw.Draw(img).rectangle((700, 2000, 720, 2015), fill=0)  # below the engine's blank-page threshold
    assert prepare_page(img) == (None, None) == prepare_page(img, auto_crop=True)


# --- coordinates -----------------------------------------------------------------------------------


def test_bbox_round_trip_is_within_model_quantisation():
    rnd, crop = random.Random(3), (212, 388, 1377, 1901)
    w, h = region_size(crop, A4)
    for _ in range(500):
        x0, y0 = rnd.uniform(crop[0], crop[2] - 20), rnd.uniform(crop[1], crop[3] - 20)
        true = (x0, y0, rnd.uniform(x0 + 5, crop[2]), rnd.uniform(y0 + 5, crop[3]))
        norm = tuple(round((v - o) / n * 1000) for v, o, n in zip(true, crop[:2] * 2, (w, h) * 2))
        page = remap_page_bboxes(make_page([make_block(norm, (w, h), "Text", 0, "x")], (w, h)), crop, A4)
        block = page["blocks"][0]
        for got, want, n in zip(block["bbox"], true, (w, h) * 2):
            assert abs(got - want) <= n / 2000 + 1 + 1e-6  # half a 0-1000 step, plus integer rounding upstream
        bx0, by0, bx1, by1 = block["bbox"]
        assert block["polygon"] == [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]


@pytest.mark.parametrize("through_json", [False, True])  # make_page shares one list; a JSON copy has two
def test_each_block_moves_exactly_once(through_json):
    page = make_page([make_block((0, 0, 1000, 1000), (800, 600), "Text", i, "x") for i in range(3)], (800, 600))
    if through_json:
        page = json.loads(json.dumps(page))
    remap_page_bboxes(page, (100, 50, 900, 650), A4)
    assert page["image_bbox"] == [0.0, 0.0, 1588.0, 2246.0]
    assert [b["bbox"] for b in page["blocks"] + page["text_lines"]] == [[100.0, 50.0, 900.0, 650.0]] * 6


def test_remap_without_crop_changes_nothing():
    page = make_page([make_block((10, 20, 300, 400), A4, "Text", 0, "x")], A4)
    before = json.dumps(page)
    assert json.dumps(remap_page_bboxes(page, None, A4)) == before


# --- backends --------------------------------------------------------------------------------------


def fake_ocr(sent: Image.Image) -> str:
    """One Text block around the ink of whatever image the model was given."""
    x0, y0, x1, y1 = sent.convert("L").point(lambda v: 255 * (v < 128)).getbbox()
    norm = (x0 / sent.width, y0 / sent.height, x1 / sent.width, y1 / sent.height)
    return "<|Text|>" + "".join(f"<|{round(v * 1000)}|>" for v in norm) + "<p>word</p>"


FAKE_ENGINE = """#!{python}
import json, sys
sys.path[:0] = {path!r}
from PIL import Image
from test_auto_crop import fake_ocr
arg = lambda name: sys.argv[sys.argv.index(name) + 1]
open({log!r}, "a").write(arg("--slots") + " " + arg("--ctx") + "\\n")
with open(arg("--output"), "w") as out:
    for line in open(arg("--tasks")):
        task = json.loads(line)
        img = Image.open(task["image_path"])
        print(json.dumps(dict(page_id=task["page_id"], finish_reason="stop", tokens=img.width * img.height,
                              raw=fake_ocr(img))), file=out)
"""


@pytest.fixture
def scans(tmp_path):
    folder = tmp_path / "scans"
    folder.mkdir()
    img = paper(tone=240, noise=4)
    ink = write_text(img, (430, 520, 1160, 1640))
    img.save(folder / "a.png")
    paper().save(folder / "b.png")
    return folder, ink


def check_results(out, ink):
    page = json.loads((out / "a" / "results.json").read_text())["a"][0]
    assert page["image_bbox"] == [0.0, 0.0, 1588.0, 2246.0]
    assert page["blocks"][0]["bbox"] == pytest.approx(ink, abs=5)
    assert page["text_lines"][0]["bbox"] == page["blocks"][0]["bbox"]
    blank = json.loads((out / "b" / "results.json").read_text())["b"][0]
    assert blank["blocks"] == [] and blank["image_bbox"] == [0.0, 0.0, 1588.0, 2246.0]


def test_native_backend_through_the_cli(scans, tmp_path, monkeypatch, capsys):
    folder, ink = scans
    engine, log = tmp_path / "engine", tmp_path / "log"
    engine.write_text(FAKE_ENGINE.format(python=sys.executable, path=sys.path, log=str(log)))
    engine.chmod(0o755)
    monkeypatch.setattr(native_backend, "locate_native_binary", lambda: (engine, None))
    pixels = {}
    for name, extra in {"plain": [], "crop": ["--auto-crop"], "slots": ["--auto-crop", "--slots", "12"]}.items():
        out = tmp_path / name
        args = [str(folder), "-o", str(out), "--backend", "native", "--model", str(engine), "--mmproj", str(engine)]
        assert cli.main(args + extra) == 0
        check_results(out, ink)
        pixels[name] = json.loads(capsys.readouterr().out)["tokens"]
    assert pixels["crop"] < 0.5 * pixels["plain"]
    assert log.read_text().splitlines() == ["8 53248", "8 53248", "12 79872"]


@pytest.mark.parametrize("auto_crop", [False, True])
def test_server_backend(scans, tmp_path, monkeypatch, auto_crop):
    folder, ink = scans

    class FakeClient:
        def __init__(self, url):
            pass

        def generate(self, png_bytes, prompt, max_tokens):
            import io

            return server_backend.Generation(raw=fake_ocr(Image.open(io.BytesIO(png_bytes))), finish_reason="stop")

    monkeypatch.setattr(server_backend, "StreamingClient", FakeClient)
    args = [str(folder), "-o", str(tmp_path / "out"), "--url", "http://127.0.0.1:1/v1"]
    assert cli.main(args + ["--auto-crop"] * auto_crop) == 0
    check_results(tmp_path / "out", ink)


def test_failed_page_is_reported_full_size_and_retried_on_rerun(scans, tmp_path, monkeypatch):
    folder, ink = scans

    class DeadClient:
        def __init__(self, url):
            pass

        def generate(self, *_):
            return server_backend.Generation(error="boom")

    monkeypatch.setattr(server_backend, "StreamingClient", DeadClient)
    out = tmp_path / "out"
    assert cli.main([str(folder), "-o", str(out), "--url", "http://127.0.0.1:1/v1", "--auto-crop"]) == 1
    block = json.loads((out / "a" / "results.json").read_text())["a"][0]["blocks"][0]
    assert block["error"] and block["bbox"] == [0.0, 0.0, 1588.0, 2246.0]

    calls = []

    class LiveClient(DeadClient):
        def generate(self, png_bytes, prompt, max_tokens):
            import io

            calls.append(prompt)
            return server_backend.Generation(raw=fake_ocr(Image.open(io.BytesIO(png_bytes))), finish_reason="stop")

    monkeypatch.setattr(server_backend, "StreamingClient", LiveClient)
    for _ in range(2):  # the first rerun recovers the page, the second resumes it from the checkpoint
        assert cli.main([str(folder), "-o", str(out), "--url", "http://127.0.0.1:1/v1", "--auto-crop"]) == 0
        check_results(out, ink)
        assert len(calls) == 1
