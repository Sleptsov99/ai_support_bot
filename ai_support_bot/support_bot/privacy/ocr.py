"""Screenshots without a GPU: Tesseract OCR on this server + rules (no model, ~1-2 s per picture).

Returns the same structure as LocalModel.read_image, so MediaReader works with either. The OCR text itself is
never sent anywhere: only the fields below, and numbers are cut to the last 4 digits.
Env: OCR_LANGS (default "ara+eng+fra+rus"), OCR_TIMEOUT (seconds, default 20), OCR_MIN_CONF (default 50: words
Tesseract is less sure about are dropped - on a photo without text it "reads" noise like "ee le 2 |").
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
from pathlib import Path

from .redact import luhn_ok

log = logging.getLogger(__name__)

_DATA = Path(__file__).resolve().parents[1] / "data" / "payment_methods.json"
# Letter codes must stand alone: "Table 2" is not "LE 2" (a photo of a cupcake once became "amount: le 2")
_CURRENCY = (r"(?:(?<![^\W\d_])(?:EGP|LE|NGN|KES|KSh|TZS|TSh|ZMW|GHS|XOF|CFA|FCFA|CDF|ARS|USD|USDT|KGS|сом|ETB|ZAR|TRY|"
             r"AZN|SAR|JOD|جنيه|ريال)(?![^\W\d_])|E£|GH₵|ج\.م|₦|\$|₺)")
_AMOUNT = re.compile(rf"(?:{_CURRENCY}\s*(\d[\d\s.,]{{0,12}}\d|\d))|(?:(\d[\d\s.,]{{0,12}}\d|\d)\s*{_CURRENCY})", re.I)
_DATETIME = re.compile(r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}(?:[ ,T]+\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?)?|\b\d{1,2}:\d{2}(?:\s?[AP]M)?\b", re.I)
_SUCCESS = re.compile(r"success|successful|completed|approved|done|ناجح|بنجاح|تمت|تم بنجاح|réussi|effectué|exitos|успешно|выполнен", re.I)
_FAILED = re.compile(r"fail|declined|rejected|error|insufficient|cancel|فشل|مرفوض|خطأ|رصيد غير كاف|échou|refus|error|ошибк|отклон", re.I)
_PENDING = re.compile(r"pending|processing|in progress|قيد|جار|en cours|pendiente|в обработке|ожида", re.I)
_RECEIPT = re.compile(r"receipt|transfer|transaction|reference|ref\.?|sent|إيصال|تحويل|عملية|رقم مرجعي|reçu|transfert|recibo|чек|перевод|квитанц", re.I)
_WITHDRAW = re.compile(r"withdraw|payout|سحب|retrait|retiro|вывод", re.I)
_ID_DOC = re.compile(r"passport|national id|identity card|date of birth|بطاقة الرقم القومي|جواز سفر|تاريخ الميلاد|passeport|carte d.identit|pasaporte|паспорт|дата рождения", re.I)
_SENDER = re.compile(r"(?:from|sender|من|المرسل|de la part|expéditeur|от|отправитель)\s*:?\s*\+?([\d \-]{7,20}\d)", re.I)
# Tesseract gives an Arabic line right to left: "01001982785 من:" - the number comes before the label
_SENDER_RTL = re.compile(r"\+?(\d[\d \-]{6,19}\d)\s*(?:من|المرسل)\s*:")
_DIGITS = re.compile(r"\d[\d \-]{11,22}\d")


def _methods() -> list[str]:
    try:
        geo = json.loads(_DATA.read_text(encoding="utf-8"))["geo"]
    except (OSError, ValueError, KeyError):
        return []
    names = {m for g in geo.values() for m in g.get("deposit", [])}
    return sorted(names, key=len, reverse=True)


class OcrReader:
    def __init__(self, langs: str | None = None, timeout: float | None = None, binary: str = "tesseract"):
        self.langs = langs or os.environ.get("OCR_LANGS", "ara+eng+fra+rus")
        self.timeout = timeout or float(os.environ.get("OCR_TIMEOUT", "20"))
        self.binary = binary
        self.min_conf = float(os.environ.get("OCR_MIN_CONF", "50"))
        self.methods = _methods()

    @classmethod
    def available(cls) -> bool:
        return shutil.which("tesseract") is not None

    async def ocr(self, data: bytes) -> str | None:
        try:
            proc = await asyncio.create_subprocess_exec(
                self.binary, "stdin", "stdout", "-l", self.langs, "--psm", "6", "tsv",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(data), self.timeout)
        except (OSError, asyncio.TimeoutError) as exc:
            log.warning("ocr failed: %s", exc)
            return None
        if proc.returncode != 0:
            log.warning("ocr failed: %s", err.decode(errors="replace")[:200])
            return None
        return tsv_to_text(out.decode(errors="replace"), self.min_conf)

    async def read_image(self, data: bytes, mime: str) -> dict | None:
        text = await self.ocr(data)
        return parse_ocr(text, self.methods) if text is not None else None


def tsv_to_text(tsv: str, min_conf: float = 60) -> str:
    """Tesseract TSV -> text of the words it is sure about, line by line. Plain text (no TSV header) is kept."""
    rows = tsv.splitlines()
    if not rows or not rows[0].startswith("level\t"):
        return tsv
    lines: dict[tuple, list[str]] = {}
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or not cols[11].strip():
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            continue
        if conf >= min_conf:
            lines.setdefault((cols[1], cols[2], cols[3], cols[4]), []).append(cols[11].strip())
    return "\n".join(" ".join(words) for words in lines.values())


def parse_ocr(text: str, methods: list[str] | None = None) -> dict:
    flat = re.sub(r"\s+", " ", text or "").strip()
    if len(re.sub(r"\W", "", flat)) < 8:
        return {"kind": "other", "summary": "unreadable"}
    if _ID_DOC.search(flat):
        return {"kind": "id_document", "summary": "identity document"}
    for m in _DIGITS.finditer(flat):
        if luhn_ok(m.group(0)) and len(re.sub(r"\D", "", m.group(0))) >= 15 and not _RECEIPT.search(flat):
            return {"kind": "bank_card", "summary": "bank card"}
    method = next((m for m in (methods or _methods()) if re.search(re.escape(m.split(" (")[0]), flat, re.I)), None)
    amount = _AMOUNT.search(flat)
    status = ("failed" if _FAILED.search(flat) else "successful" if _SUCCESS.search(flat)
              else "pending" if _PENDING.search(flat) else None)
    error = None
    if status == "failed":
        line = next((ln.strip() for ln in (text or "").splitlines() if _FAILED.search(ln)), "")
        error = re.sub(r"\d{5,}", lambda x: "****" + x.group(0)[-4:], line)[:120] or None
    when = _DATETIME.search(flat)
    if status == "failed" and not amount:
        kind = "error_screen"
    elif _WITHDRAW.search(flat):
        kind = "withdrawal_request"
    elif _RECEIPT.search(flat) or (amount and method):
        kind = "payment_receipt"
    else:
        kind = "other"
    if kind == "other" and not (method or status):
        # no receipt words, no payment method, no status: whatever digits OCR found are noise, not an amount
        return {"kind": "photo", "summary": "no receipt, payment screen or error message: no payment text on it"}
    summary = {"payment_receipt": "payment receipt", "withdrawal_request": "withdrawal request",
               "error_screen": "error screen", "other": "screenshot"}[kind]
    return {"kind": kind, "summary": summary + " (read by OCR)", "method": method,
            "amount": re.sub(r"\s+", " ", amount.group(0)).strip() if amount else None,
            "datetime": when.group(0) if when else None, "status": status, "error_text": error,
            "sender_last4": re.sub(r"\D", "", sender.group(1))[-4:]
            if (sender := _SENDER.search(flat) or _SENDER_RTL.search(flat)) else None}
