"""Managed patched llama-server + torch-free bounded-RAM streaming backend."""
from __future__ import annotations

import base64
import contextlib
import http.client
import itertools
import json
import logging
import math
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urlsplit

from PIL import Image

from .auto_crop import region_size, remap_page_bboxes
from .pages import PageRef, PageSource, detect_repeat_token, encode_png, is_runaway, prepare_page
from .parser import build_full_page, clean_html, make_block, make_page, strip_end_marker
from .presets import ModelPreset, RuntimeProfile

log = logging.getLogger("datalab_inference.server")

TIMEOUT_SECONDS = 600.0
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 1.5
QUEUE_PAGES = 2
QUEUE_BYTES = 48 << 20
_TAIL_CHARS = 1250
_CHECK_EVERY_CHARS = 64


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def locate_server_binary(use_metal_patch: bool = True) -> tuple[str, bool]:
    """Return (executable_path, is_patched)."""
    if use_metal_patch:
        patched = repo_root() / ".build" / "bin" / "llama-server-patched"
        if patched.exists() and os.access(patched, os.X_OK):
            return str(patched), True
    stock = shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
    if not os.access(stock, os.X_OK):
        raise FileNotFoundError(
            f"llama-server not found at {stock}. Install llama.cpp (e.g. `brew install llama.cpp`)."
        )
    return stock, False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ManagedLlamaServer:
    """Starts and cleanly stops a tuned llama-server process with unified KV & zero prompt-cache leak."""

    def __init__(
        self,
        model_path: Path,
        mmproj_path: Path,
        preset: ModelPreset,
        profile: RuntimeProfile,
        use_metal_patch: bool = True,
        log_path: Optional[Path] = None,
    ):
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.preset = preset
        self.profile = profile
        self.use_metal_patch = use_metal_patch
        self.log_path = log_path
        self.port = _free_port()
        self.proc: Optional[subprocess.Popen] = None
        self._log_fp = None
        self.is_patched = False

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> "ManagedLlamaServer":
        binary, self.is_patched = locate_server_binary(self.use_metal_patch)
        p = self.profile
        cmd = [
            binary,
            "-m", str(self.model_path),
            "--mmproj", str(self.mmproj_path),
            "-ngl", "99",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--parallel", str(p.slots),
            "--ctx-size", str(p.ctx_size),
            "--alias", self.preset.alias,
            "--jinja",
            "--special",
            "--kv-unified",
            "--kv-unified-per-slot", str(p.per_slot_ctx),
            "--cache-ram", "0",
            "--ctx-checkpoints", "0",
            "--no-cache-prompt",
            "--no-cache-idle-slots",
            "-b", str(p.batch_size),
            "-ub", str(p.ubatch_size),
            "--mtmd-batch-max-tokens", str(p.mtmd_batch_max_tokens),
        ]
        if p.q8_kv:
            cmd.extend(["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"])

        env = dict(os.environ)
        env["MallocLargeCache"] = "0"
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = self.log_path.open("w", encoding="utf-8")
            out_target = self._log_fp
        else:
            out_target = subprocess.DEVNULL

        log.info(
            "Starting llama-server (%s, profile=%s, slots=%d, ctx=%d, q8_kv=%s) on :%d",
            "patched Metal4" if self.is_patched else "stock ggml",
            p.name, p.slots, p.ctx_size, p.q8_kv, self.port,
        )
        self.proc = subprocess.Popen(
            cmd, stdout=out_target, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        self._wait_ready()
        return self

    def _wait_ready(self, timeout_s: float = 180.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc is None or self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited prematurely (code={self.proc.returncode if self.proc else None})"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(0.25)
        raise TimeoutError("llama-server did not become healthy within timeout")

    def __exit__(self, *_) -> None:
        if self.proc is not None and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.proc.pid, signal.SIGINT)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        if self._log_fp is not None:
            self._log_fp.close()


@dataclass
class Generation:
    raw: str = ""
    finish_reason: Optional[str] = None
    tokens: int = 0
    error: Optional[str] = None

    @property
    def should_retry(self) -> bool:
        if self.error:
            return True
        return detect_repeat_token(self.raw) or (
            len(self.raw) > 50 and detect_repeat_token(self.raw, cut_from_end=50)
        )


class StreamingClient:
    def __init__(self, url: str, png_level: int = 1):
        parts = urlsplit(url.rstrip("/"))
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"Expected http:// server URL, got {url!r}")
        self.host, self.port, self.base = parts.hostname, parts.port or 80, parts.path
        self.png_level = png_level
        self.stop = threading.Event()
        self._sockets: set[socket.socket] = set()
        self.model = self._model_id()

    def _connect(self) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=TIMEOUT_SECONDS)
        conn.connect()
        return conn

    def _model_id(self) -> str:
        conn = self._connect()
        try:
            conn.request("GET", f"{self.base}/models")
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"GET {self.base}/models returned {resp.status}: {body[:200]!r}")
            return json.loads(body)["data"][0]["id"]
        finally:
            conn.close()

    def _body(self, png_bytes: bytes, prompt: str, max_tokens: int, temperature: float, top_p: float):
        mark = "@IMAGE@"
        req = {
            "model": self.model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": mark}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        head, tail = json.dumps(req).encode().split(mark.encode())
        prefix = b"data:image/png;base64,"
        step = 3 << 16

        def url_chunks() -> Iterator[bytes]:
            yield prefix
            for i in range(0, len(png_bytes), step):
                yield base64.b64encode(png_bytes[i : i + step])

        url_len = len(prefix) + 4 * math.ceil(len(png_bytes) / 3)
        return len(head) + url_len + len(tail), itertools.chain([head], url_chunks(), [tail])

    def _stream(self, png_bytes: bytes, prompt: str, max_tokens: int, temperature: float, top_p: float) -> Generation:
        length, chunks = self._body(png_bytes, prompt, max_tokens, temperature, top_p)
        conn = self._connect()
        sock, resp = conn.sock, None
        self._sockets.add(sock)
        try:
            conn.request(
                "POST",
                f"{self.base}/chat/completions",
                body=chunks,
                headers={"Content-Type": "application/json", "Content-Length": str(length)},
            )
            resp = conn.getresponse()
            if resp.status != 200:
                return Generation(error=f"HTTP {resp.status}: {resp.read(400)!r}")
            out = Generation()
            pieces: list[str] = []
            tail, unchecked = "", 0
            for line in resp:
                if self.stop.is_set():
                    return Generation(error="stopped")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                ev = json.loads(data)
                if "error" in ev:
                    return Generation(error=str(ev["error"]))
                if ev.get("usage"):
                    out.tokens = ev["usage"].get("completion_tokens", 0)
                for ch in ev.get("choices") or []:
                    out.finish_reason = ch.get("finish_reason") or out.finish_reason
                    piece = (ch.get("delta") or {}).get("content")
                    if piece:
                        pieces.append(piece)
                        tail = (tail + piece)[-_TAIL_CHARS:]
                        unchecked += len(piece)
                if unchecked >= _CHECK_EVERY_CHARS:
                    unchecked = 0
                    if is_runaway(tail):
                        out.finish_reason = "loop"
                        break
            if out.finish_reason is None:
                return Generation(error="stream ended without finish_reason")
            out.raw = "".join(pieces)
            if out.finish_reason != "loop":
                out.raw = strip_end_marker(out.raw)
            return out
        except Exception as e:
            return Generation(error=f"{type(e).__name__}: {e}")
        finally:
            self._sockets.discard(sock)
            if resp is not None:
                resp.close()
            conn.close()

    def generate(self, png_bytes: bytes, prompt: str, max_tokens: int) -> Generation:
        res = self._stream(png_bytes, prompt, max_tokens, 0.0, 0.1)
        for retry in range(MAX_RETRIES):
            if self.stop.is_set() or not res.should_retry:
                break
            if res.error:
                time.sleep(RETRY_WAIT_SECONDS * (retry + 1))
            res = self._stream(
                png_bytes, prompt, max_tokens, min(0.2 * (retry + 1), 0.8), 0.1 if res.error else 0.95
            )
        return res


class _BoundedQueue:
    def __init__(self, max_pages: int = QUEUE_PAGES, max_bytes: int = QUEUE_BYTES):
        self._max_pages, self._max_bytes = max_pages, max_bytes
        self._items: deque = deque()
        self._bytes = 0
        self._closed = False
        self._cv = threading.Condition()

    def put(self, item, nbytes: int) -> None:
        with self._cv:
            while not self._closed and self._items and (
                len(self._items) >= self._max_pages or self._bytes + nbytes > self._max_bytes
            ):
                self._cv.wait()
            if self._closed:
                return
            self._items.append((item, nbytes))
            self._bytes += nbytes
            self._cv.notify_all()

    def get(self):
        with self._cv:
            while not self._items and not self._closed:
                self._cv.wait()
            if not self._items:
                return None
            item, nbytes = self._items.popleft()
            self._bytes -= nbytes
            self._cv.notify_all()
            return item

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()


def run_server_backend(
    input_path: Path,
    output_dir: Path,
    preset: ModelPreset,
    profile: RuntimeProfile,
    model_path: Optional[Path] = None,
    mmproj_path: Optional[Path] = None,
    page_range: Optional[list[int]] = None,
    dpi: int = 192,
    prompt_override: Optional[str] = None,
    server_url: Optional[str] = None,
    use_metal_patch: bool = True,
    auto_crop: bool = False,
) -> dict:
    """Run full-page OCR via managed patched llama-server (or existing --url) with resumable JSONL checkpoints."""
    t0 = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    prompt = prompt_override or preset.full_page_prompt

    ckpt_path = output_dir / "pages.jsonl"
    done_pages: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if not any(block["error"] for block in rec["page"]["blocks"]):
                    done_pages[rec["key"]] = rec["page"]

    ctx_mgr = (
        contextlib.nullcontext(server_url)
        if server_url
        else ManagedLlamaServer(
            model_path=model_path,
            mmproj_path=mmproj_path,
            preset=preset,
            profile=profile,
            use_metal_patch=use_metal_patch,
            log_path=output_dir / "server.log",
        )
    )

    with PageSource(input_path, page_range=page_range, dpi=dpi) as source, ctx_mgr as srv:
        url = srv if isinstance(srv, str) else srv.url
        is_patched = False if isinstance(srv, str) else srv.is_patched
        client = StreamingClient(url)
        pending = [(pos, ref) for pos, ref in enumerate(source.refs) if ref.key not in done_pages]

        q = _BoundedQueue()
        write_lock = threading.Lock()
        results: dict[str, dict] = dict(done_pages)
        errors: list[str] = []
        total_tokens = 0

        def producer() -> None:
            try:
                for pos, ref in pending:
                    img = source.load(ref)
                    orig_size = img.size
                    scaled, crop_box = prepare_page(img, auto_crop)
                    if scaled is None:
                        q.put((pos, ref, orig_size, None, None), 0)
                    else:
                        png_bytes = encode_png(scaled, level=1)
                        q.put((pos, ref, orig_size, crop_box, png_bytes), len(png_bytes))
            finally:
                q.close()

        def worker() -> None:
            nonlocal total_tokens
            while True:
                item = q.get()
                if item is None:
                    return
                pos, ref, orig_size, crop_box, png_bytes = item
                if png_bytes is None:
                    page_dict = make_page([], orig_size)
                    gen_tokens = 0
                else:
                    gen = client.generate(png_bytes, prompt, preset.max_tokens_full_page)
                    gen_tokens = gen.tokens
                    region = region_size(crop_box, orig_size)
                    import io

                    with Image.open(io.BytesIO(png_bytes)) as sent_img:
                        page_dict = build_full_page(gen.raw, gen.finish_reason, region, sent_img)
                    if page_dict is None:
                        if gen.error:
                            errors.append(f"{ref.key}: {gen.error}")
                            crop_box = None  # a failed page is reported as one full-page block
                            page_dict = make_page(
                                [make_block((0, 0, 1000, 1000), orig_size, "Text", 0, "", 0.0, error=True)],
                                orig_size,
                            )
                        else:
                            # Keep best-effort parsed HTML on partial/unusual pages rather than dropping text
                            from .parser import parse_full_page

                            parsed = parse_full_page(gen.raw)
                            blocks = [
                                make_block(b.bbox, region, b.label, idx, clean_html(b.html), 1.0)
                                for idx, b in enumerate(parsed)
                            ]
                            page_dict = make_page(blocks, region)
                    remap_page_bboxes(page_dict, crop_box, orig_size)

                page_dict["page"] = (ref.index + 1) if ref.index is not None else (pos + 1)
                with write_lock:
                    total_tokens += gen_tokens
                    results[ref.key] = page_dict
                    with ckpt_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps({"key": ref.key, "page": page_dict}, ensure_ascii=False) + "\n")

        prod_t = threading.Thread(target=producer, daemon=True)
        workers = [threading.Thread(target=worker, daemon=True) for _ in range(profile.client_workers)]
        prod_t.start()
        for w in workers:
            w.start()
        prod_t.join()
        for w in workers:
            w.join()

        # Write Surya-compatible results.json per document stem
        by_name: dict[str, list[dict]] = {}
        for ref in source.refs:
            by_name.setdefault(ref.name, []).append(results[ref.key])
        written: list[Path] = []
        for stem, pages_list in by_name.items():
            res_dir = output_dir / stem
            res_dir.mkdir(parents=True, exist_ok=True)
            res_path = res_dir / "results.json"
            res_path.write_text(json.dumps({stem: pages_list}, ensure_ascii=False), encoding="utf-8")
            written.append(res_path)

    elapsed = time.monotonic() - t0
    return {
        "backend": "server",
        "metal_patched": is_patched,
        "profile": profile.name,
        "pages": len(source.refs),
        "tokens": total_tokens,
        "elapsed_s": round(elapsed, 3),
        "s_per_page": round(elapsed / max(1, len(source.refs)), 3),
        "errors": errors,
        "outputs": [str(p) for p in written],
    }
