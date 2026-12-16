"""Second OCR engine on the CPU: PaddleOCR models through RapidOCR / ONNX Runtime.

Real files 16.12: Tesseract loses big headings and coloured lines ("-5.000F" of Wave, "-4 900 FCFA" of Orange Money CI,
the date of a small PDF receipt "7:50:19 AM Oct 22,2026"), which the PaddleOCR detector finds in ~1 s on the CPU.
The package brings a Latin + digits model. Arabic and Cyrillic screens are read with the PP-OCRv5 Arabic / Cyrillic
recognition models (Hugging Face, PaddlePaddle/<script>_PP-OCRv5_mobile_rec_onnx: inference.onnx + inference.yml),
put in OCR_RAPID_MODELS as <script>.onnx and <script>.yml (the Dockerfile downloads them). Without them the Latin
model is used. Optional: without the package (``pip install rapidocr_onnxruntime``) or with OCR_RAPID=0 nothing
changes.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re

log = logging.getLogger(__name__)

_ENGINES: dict[str, object] = {}
_FAILED: set[str] = set()
SCRIPTS = ("arabic", "cyrillic")
# PaddleOCR keeps these runs in reading order when it turns an Arabic line (read right to left) around
_LTR_RUN = re.compile(r"[a-zA-Z0-9\u0660-\u0669\u06f0-\u06f9 :*./%+,@_#$-]")
_LOCK: dict[int, asyncio.Semaphore] = {}


def available() -> bool:
    if os.environ.get("OCR_RAPID", "1") in ("0", "false", "no"):
        return False
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except Exception:
        return False
    return "latin" not in _FAILED


def script_of(text: str | None) -> str:
    """The recognition model for a screen, by the letters Tesseract found on it."""
    text = text or ""
    if re.search("[\u0600-\u06ff]{3}", text):
        return "arabic"
    if re.search("[\u0400-\u04ff]{3}", text):
        return "cyrillic"
    return "latin"


def _model_files(script: str) -> tuple[str, str] | None:
    folder = os.environ.get("OCR_RAPID_MODELS", "/opt/ocr_models")
    model = os.path.join(folder, f"{script}.onnx")
    if not os.path.isfile(model):
        return None
    for name in (f"{script}_dict.txt", f"{script}.yml"):
        if os.path.isfile(os.path.join(folder, name)):
            return model, os.path.join(folder, name)
    return None


def _keys(path: str) -> list[str]:
    if path.endswith(".yml"):
        import yaml

        with open(path, encoding="utf-8") as fh:
            return [str(c) for c in yaml.safe_load(fh)["PostProcess"]["character_dict"]]
    with open(path, encoding="utf-8") as fh:
        return [line.rstrip("\r\n") for line in fh if line.rstrip("\r\n")]


def _engine(script: str = "latin"):
    if script != "latin" and (script in _FAILED or not _model_files(script)):
        script = "latin"
    if script not in _ENGINES and script not in _FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR

            threads = int(os.environ.get("OCR_RAPID_THREADS", "2"))
            eng = RapidOCR(intra_op_num_threads=threads, inter_op_num_threads=1)
            if script != "latin":
                from rapidocr_onnxruntime.ch_ppocr_v3_rec import TextRecognizer
                from rapidocr_onnxruntime.rapid_ocr_api import root_dir
                from rapidocr_onnxruntime.utils import concat_model_path, read_yaml

                model, keys = _model_files(script)
                cfg = dict(concat_model_path(read_yaml(str(root_dir / "config.yaml")))["Rec"])
                cfg.update(model_path=model, keys_path=_keys(keys), intra_op_num_threads=threads,
                           inter_op_num_threads=1)
                eng.text_recognizer = TextRecognizer(cfg)
            _ENGINES[script] = eng
        except Exception as exc:  # a broken install or model must never break the bot
            log.warning("rapidocr %s unavailable: %r", script, exc)
            _FAILED.add(script)
            return _engine("latin") if script != "latin" else None
    return _ENGINES.get(script)


def arabic_order(text: str) -> str:
    """The Arabic model gives a line in the order of the picture (left to right); turn it into reading order and
    keep Latin words, numbers and Arabic-Indic numbers as they are (PaddleOCR ``pred_reverse``)."""
    parts: list[str] = []
    run = ""
    for ch in text:
        if _LTR_RUN.match(ch):
            run += ch
        else:
            if run:
                parts.append(run)
                run = ""
            parts.append(ch)
    if run:
        parts.append(run)
    return "".join(reversed(parts))


def lines_from_boxes(result, rtl: bool = False) -> str:
    """RapidOCR gives one box per word group; the boxes on one row become one line, rows top to bottom.
    With ``rtl`` a row with Arabic words is put together from right to left, as Tesseract gives it."""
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
    out = []
    for row in rows:
        words = sorted(row[2])
        if rtl and any(re.search("[\u0600-\u06ff]", t) for _, t in words):
            words.reverse()
        out.append(" ".join(t for _, t in words))
    return "\n".join(out)


def _read(data: bytes, script: str = "latin") -> str | None:
    eng = _engine(script)
    if eng is None:
        return None
    try:
        import io

        import numpy as np
        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        result, _ = eng(np.array(im)[:, :, ::-1])  # RGB -> BGR (OpenCV order)
        if eng is _ENGINES.get("arabic"):
            result = [(box, arabic_order(str(text)), conf) for box, text, conf in result or ()]
            return lines_from_boxes(result, rtl=True)
        return lines_from_boxes(result)
    except Exception as exc:
        log.warning("rapidocr failed: %r", exc)
        return None


async def read_text(data: bytes, timeout: float = 20, script: str = "latin") -> str | None:
    loop = asyncio.get_running_loop()
    sem = _LOCK.get(id(loop))
    if sem is None:
        sem = _LOCK[id(loop)] = asyncio.Semaphore(int(os.environ.get("OCR_RAPID_CONCURRENCY", "2")))
    async with sem:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_read, data, script), timeout)
        except asyncio.TimeoutError:
            log.warning("rapidocr timed out")
            return None
