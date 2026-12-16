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
_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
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
            # real files 16.12: the angle classifier turns a short number box upside down ("900" read as "006"); the
            # screenshots are upright, a picture lying on its side is turned by the OCR variants before
            eng.use_angle_cls = os.environ.get("OCR_RAPID_ANGLE", "0") == "1"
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


_NUMBER_TOKEN = re.compile(r"(?:[A-Z]{3}\s?)?\d[\d.,]*\d(?:\s?[A-Z]{3}\b)?")
_ARABIC_LETTERS = re.compile("[\u0621-\u064a]{2}")


def mix_box(ar: str, ar_conf: float, la: str, la_conf: float) -> str:
    """One box read by both models. The Arabic model loses or turns around Latin numbers ("تم رفض إيداع بمبلغ عبر"
    for "... بمبلغ EGP 500.00 عبر"), the Latin model cannot read Arabic letters: Arabic words come from the first,
    numbers that only the Latin model saw are added, and a box without Arabic words is the Latin reading."""
    if not _ARABIC_LETTERS.search(ar):
        return la if la_conf >= 0.5 or ar_conf < la_conf else ar
    digits = re.sub(r"\D", "", ar.translate(_INDIC_DIGITS))
    extra = [t for t in _NUMBER_TOKEN.findall(la) if len(re.sub(r"\D", "", t)) >= 2
             and re.sub(r"\D", "", t) not in digits]
    if not extra or la_conf < 0.5:
        return ar
    # "9جنيه" next to the Latin "298.00": the single digit is what the Arabic model kept of the number
    ar = re.sub(r"(?<![\d\u0660-\u0669.,])[0-9\u0660-\u0669](?![\d\u0660-\u0669.,])", "", ar)
    return " ".join([ar, *extra])


def _mixed(ar_eng, la_eng, img) -> list:
    """Real files 16.12: the boxes found once, each one read by the Arabic and by the Latin model."""
    boxes, _ = ar_eng.text_detector(img)
    if boxes is None or len(boxes) < 1:
        return []
    boxes = ar_eng.sorted_boxes(boxes)
    crops = ar_eng.get_crop_img_list(img, boxes)
    if ar_eng.use_angle_cls:
        crops, _, _ = ar_eng.text_cls(crops)
    ar, _ = ar_eng.text_recognizer(crops)
    la, _ = la_eng.text_recognizer(crops)
    out = []
    for box, (a_text, a_conf), (l_text, l_conf) in zip(boxes, ar, la):
        a_conf, l_conf = float(a_conf), float(l_conf)
        if max(a_conf, l_conf) < 0.5:
            continue
        out.append((box.tolist(), mix_box(arabic_order(str(a_text)), a_conf, str(l_text), l_conf),
                    max(a_conf, l_conf)))
    return out


def _read(data: bytes, script: str = "latin", scale: int = 1) -> str | None:
    eng = _engine(script)
    if eng is None:
        return None
    try:
        import io

        import numpy as np
        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        limit = int(os.environ.get("OCR_RAPID_MAX_SIDE", "3200"))
        if scale == 1 and max(im.size) > limit:  # a 4000x3000 phone photo: the same text in a quarter of the time
            k = limit / max(im.size)
            im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        if scale > 1:  # small screenshots: the Arabic model reads small letters and digits better twice as big
            if max(im.size) * scale > 3200:
                return None
            im = im.resize((im.width * scale, im.height * scale), Image.LANCZOS)
        img = np.array(im)[:, :, ::-1]  # RGB -> BGR (OpenCV order)
        latin = _engine("latin")
        if eng is _ENGINES.get("arabic") and latin is not None and latin is not eng:
            return lines_from_boxes(_mixed(eng, latin, img), rtl=True)
        result, _ = eng(img)
        return lines_from_boxes(result)
    except Exception as exc:
        log.warning("rapidocr failed: %r", exc)
        return None


async def read_text(data: bytes, timeout: float = 20, script: str = "latin", scale: int = 1) -> str | None:
    loop = asyncio.get_running_loop()
    sem = _LOCK.get(id(loop))
    if sem is None:
        sem = _LOCK[id(loop)] = asyncio.Semaphore(int(os.environ.get("OCR_RAPID_CONCURRENCY", "2")))
    async with sem:
        try:
            return await asyncio.wait_for(asyncio.to_thread(_read, data, script, scale), timeout)
        except asyncio.TimeoutError:
            log.warning("rapidocr timed out")
            return None
