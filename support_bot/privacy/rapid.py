"""Second OCR engine on the CPU: PaddleOCR models (PP-OCRv3, Latin + digits) through RapidOCR / ONNX Runtime.

Real files 16.12: Tesseract loses big headings and coloured lines ("-5.000F" of Wave, "-4 900 FCFA" of Orange Money CI,
the date of a small PDF receipt "7:50:19 AM Oct 22,2026"), which the PaddleOCR detector finds in ~1 s on the CPU.
It does not read Arabic or Cyrillic letters, so it is only a second pass that fills what Tesseract left empty.
Optional: without the package (``pip install rapidocr_onnxruntime``) or with OCR_RAPID=0 nothing changes.
"""
from __future__ import annotations

import asyncio
import logging
import os

log = logging.getLogger(__name__)

_ENGINE = None
_FAILED = False
_LOCK: dict[int, asyncio.Semaphore] = {}


def available() -> bool:
    if os.environ.get("OCR_RAPID", "1") in ("0", "false", "no"):
        return False
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except Exception:
        return False
    return not _FAILED


def _engine():
    global _ENGINE, _FAILED
    if _ENGINE is None and not _FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR

            threads = int(os.environ.get("OCR_RAPID_THREADS", "2"))
            _ENGINE = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
        except Exception as exc:  # a broken install must never break the bot
            log.warning("rapidocr unavailable: %r", exc)
            _FAILED = True
    return _ENGINE


def lines_from_boxes(result) -> str:
    """RapidOCR gives one box per word group; the boxes on one row become one line, rows top to bottom."""
    items = []
    for box, text, _conf in result or ():
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((min(ys), max(ys), min(xs), str(text)))
    items.sort()
    rows: list[list] = []
    for top, bottom, left, text in items:
        mid = (top + bottom) / 2
        for row in rows:
            if row[0] <= mid <= row[1]:
                row[2].append((left, text))
                break
        else:
            rows.append([top, bottom, [(left, text)]])
    return "\n".join(" ".join(t for _, t in sorted(row[2])) for row in rows)


def _read(data: bytes) -> str | None:
    eng = _engine()
    if eng is None:
        return None
    try:
        import io

        import numpy as np
        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        result, _ = eng(np.array(im)[:, :, ::-1])  # RGB -> BGR (OpenCV order)
        return lines_from_boxes(result)
    except Exception as exc:
        log.warning("rapidocr failed: %r", exc)
        return None


async def read_text(data: bytes, timeout: float = 20) -> str | None:
    loop = asyncio.get_running_loop()
    sem = _LOCK.get(id(loop))
    if sem is None:
        sem = _LOCK[id(loop)] = asyncio.Semaphore(int(os.environ.get("OCR_RAPID_CONCURRENCY", "2")))
    async with sem:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_read, data), timeout)
        except asyncio.TimeoutError:
            log.warning("rapidocr timed out")
            return None
