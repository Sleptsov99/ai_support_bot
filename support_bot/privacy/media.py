"""Screenshots, PDF and Word files are read on this server only; the external model gets a redacted description."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import threading
from typing import Any

import httpx

from ..core.llm import Media
from ..core.receipts import receipt_key
from ..monitoring import MONITOR, record_attachment, record_pii
from .documents import DocumentReader, kind_of
from .local_model import (
    NOT_A_RECEIPT,
    NOT_RECEIPT_KINDS,
    RECEIPT_KINDS,
    UNOPENED,
    UNREAD,
    describe_image,
)
from .redact import _KINDS, Redactor, mask_value

log = logging.getLogger(__name__)

MAX_BYTES = 8 * 1024 * 1024
IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif", "image/heic", "image/heif", "image/jpg",
               "image/pjpeg", "image/bmp", "image/tiff")
# Retest 30.11 п.5: HEIC (iPhone) and other formats Tesseract / most vision servers do not take become PNG first
_CONVERT = ("image/heic", "image/heif", "image/webp", "image/gif", "image/bmp", "image/tiff")
_HEIC_BRANDS = (b"ftypheic", b"ftypheix", b"ftyphevc", b"ftyphevx", b"ftypmif1", b"ftypmsf1", b"ftypheim", b"ftypheis")
# fields of a reading the engine may use itself (no personal data: numbers are cut to the last 4 digits)
PUBLIC_FIELDS = ("kind", "method", "amount", "datetime", "status", "direction", "sender_last4", "transaction_last4",
                 "page", "error_text", "recipient_last4", "several", "unsure")


class Seen(str):
    """A description for the external model (a plain str) that also remembers what the file looked like."""

    kind: str = "other"
    pii: tuple[dict, ...] = ()  # personal data the reader saw in the file (masked hints, for /admin/stats)
    fields: dict  # method / amount / datetime / status / direction ... as read (masked), for the engine
    receipt_key: str | None = None  # hash of the transaction: the same receipt in another chat (never the id itself)

    def __new__(cls, text: str, kind: str, fields: dict | None = None):
        obj = super().__new__(cls, text)
        obj.kind = kind
        obj.fields = dict(fields or {})
        return obj

    @property
    def is_receipt_like(self) -> bool:
        """False for a photo without any payment text: it must not count as the receipt for L1."""
        return self.kind not in NOT_RECEIPT_KINDS and self.opened and not self.unread

    @property
    def unread(self) -> bool:
        """Retest 2.12 п.2: the file is fine (it opens) but the reader did not answer in time (load)."""
        return self.kind == "unread"

    @property
    def opened(self) -> bool:
        """False: the file is broken / cannot be decoded (retest 30.11 п.10: never "thanks for the receipt")."""
        return self.kind != "unopened"

    def is_receipt_for(self, payment_kind: str | None) -> bool:
        """Retest 30.11 п.2: a deposit receipt is only a receipt / SMS from the wallet; a withdrawal also accepts
        the request in the AvaBet history. A USSD window, a draft, an AvaBet page, an error are not."""
        return self.kind in RECEIPT_KINDS.get(payment_kind or "deposit", RECEIPT_KINDS["deposit"])


class MediaReader:
    def __init__(self, consultant: Any, local: Any, http: httpx.AsyncClient | None = None,
                 image_size: str | None = None, ner: Any = None):
        self.consultant = consultant  # get_download_link(media_id, image_size)
        self.local = local  # LocalModel (vision model) or OcrReader: anything with read_image(bytes, mime)
        self.http = http or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
        self.image_size = image_size
        self.documents = DocumentReader(local)
        self.ner = ner  # NerDetector: names / addresses / documents in the OCR / PDF / Word text (stats only)

    async def describe(self, media: tuple[Media, ...]) -> list[Seen]:
        """One line per picture / PDF / Word file; a file that cannot be opened gives an "unopened" line (the
        engine says so and does not count it as the receipt). Other files (zip, audio...) are skipped."""
        out = []
        for m in media[:3]:
            mime = (m.mime_type or "").lower()
            doc = kind_of(mime, m.file_name)
            name = (m.file_name or "").lower()
            if name.endswith((".heic", ".heif")) and mime in ("", "application/octet-stream"):
                mime = "image/heic"
            if not doc and mime and mime not in IMAGE_TYPES and mime not in ("application/octet-stream",
                                                                             "binary/octet-stream"):
                continue
            decoded = False  # the picture itself opens: a failure after that is the reader's, not the file's
            try:
                data = await self._download(m, document=bool(doc))
                if not data or len(data) > MAX_BYTES:
                    raise ValueError(f"empty or larger than {MAX_BYTES} bytes")
                doc = doc or kind_of(None, None, data)  # no MIME type / octet-stream: look at the first bytes
                if doc:
                    info = await self.documents.read(data, doc)
                elif mime in ("application/octet-stream", "binary/octet-stream") and not _looks_like_image(data):
                    continue
                else:
                    data, mime = await _decodable(data, mime)
                    decoded = await _opens(data)
                    if not decoded and (fixed := await _repair(data)):
                        # real screens 07.12: a JPEG short of its last few dozen bytes (the bottom rows) is a
                        # normal screenshot, not a broken file; Tesseract does not take it as it is
                        data, mime, decoded = fixed, "image/png", True
                    info = await self.local.read_image(data, mime)
                    if not info and decoded:  # retest 2.12 п.2: busy / timed out: once more before giving up
                        info = await self.local.read_image(data, mime)
            except Exception as exc:
                log.warning("cannot read media %s: %s", m.id, exc)
                info = None
            if not info and decoded:
                # retest 2.12 п.2: the picture is fine, the reader did not answer (4 chats with files at once):
                # never "the file is broken, send it again"
                out.append(Seen(UNREAD, "unread"))
                record_attachment("unreadable", "")
                continue
            if not info:  # retest 30.11 п.10: broken / not decoded: say so, never "thanks for the receipt"
                out.append(Seen(UNOPENED, "unopened"))
                record_attachment("unopened", "")
                continue
            txn = info.pop("_txn", None)
            source = str(info.get("_source") or "")
            pii = await self._pii(info)
            text = describe_image(info)
            kind = "photo" if text == NOT_A_RECEIPT else str(info.get("kind") or "other")
            if text:
                seen = Seen(text, kind, {k: info.get(k) for k in PUBLIC_FIELDS if info.get(k) not in (None, "", "null")})
                seen.pii = tuple(pii)
                seen.receipt_key = receipt_key(txn, seen.fields) if kind in ("payment_receipt",
                                                                               "withdrawal_request") else None
                out.append(seen)
            record_attachment(kind if text else "unreadable", source)
        return out

    async def _pii(self, info: dict | None) -> list[dict]:
        """What the reader saw and hid (sender number, card, name on a receipt, document number...) -> the turn
        record of /admin/stats as origin=attachment. Only masked hints; the value only with ADMIN_PII_RAW=1.
        The OCR / PDF / Word text itself is dropped here and never goes anywhere. Never raises."""
        if not info:
            return []
        text = info.pop("_text", None)
        source = str(info.pop("_source", None) or "attachment")
        try:
            out = await self._find(info, text, source)
            record_pii(out)
            return out
        except Exception:  # stats must never break a turn
            log.debug("cannot count personal data of an attachment", exc_info=True)
            return []

    async def _find(self, info: dict, text: str | None, source: str) -> list[dict]:
        out: dict[tuple, dict] = {}
        names: set[str] = set()

        def add(kind: str, detector: str, value: str | None = None, masked: str | None = None) -> None:
            kind = kind if kind in _KINDS else "OTHER"
            masked = masked or (mask_value(kind, value) if value else "***")
            key = hmac.new(_SECRET, f"{kind}:{value or masked}".encode(), hashlib.sha256).hexdigest()[:6]
            e = {"kind": kind, "detector": detector, "origin": "attachment", "masked": masked,
                 "token": f"[{kind}_{key}]"}
            if MONITOR.pii_raw and value:
                e["value"] = value
            out.setdefault((kind, masked), e)

        if text:  # OCR / PDF / Word text: the same rules and NER as for a message
            found = list(await self.ner.find(text)) if self.ner is not None else []
            r = Redactor()
            r.redact(text, found)
            for token, kind, detector in r.last:
                value = r.original(token) or ""
                if kind == "NUMBER" and info.get("kind") == "id_document":
                    kind = "DOC"  # the number on a passport / ID is the document number
                if kind == "NUMBER" and _is_reference(text, value):
                    continue  # a transaction / reference id is not personal data
                add(kind, f"{source}/{detector}", value)
                if kind == "NAME":
                    names.add(value)
            holders = _CARDHOLDER.finditer(text) if info.get("kind") == "bank_card" else ()
            for m in [*_PARTY.finditer(text), *holders]:  # "From: Ahmed Mohamed" on a receipt, "IVAN PETROV" on a card
                name = (m.groupdict().get("val") or m.group(1)).strip()
                if not _not_a_person(name) and not any(n in name or name in n for n in names):
                    add("NAME", f"{source}/rule", name)
        for it in info.get("pii") or ():  # local vision model: kind + last 4 digits only
            if isinstance(it, dict):
                last = re.sub(r"\D", "", str(it.get("last4") or ""))[-4:]
                add(str(it.get("kind") or "OTHER").upper(), source, masked="****" + last if last else "***")
        kinds = {k for k, _ in out}
        last4 = re.sub(r"\D", "", str(info.get("sender_last4") or ""))[-4:]
        if last4 and not any(m.endswith(last4) for _, m in out):
            add("NUMBER", source, masked="****" + last4)
        if info.get("kind") == "bank_card" and "CARD" not in kinds:
            add("CARD", source, masked="****" + last4 if last4 else "****")
        if info.get("kind") == "id_document" and "DOC" not in kinds:
            add("DOC", source, masked="***")
        return list(out.values())

    async def _download(self, m: Media, document: bool = False) -> bytes | None:
        direct = getattr(self.consultant, "get_media_bytes", None)  # the local demo keeps uploads in memory
        if direct is not None:
            return await direct(m.id)
        link = await self.consultant.get_download_link(m.id, None if document else self.image_size)
        uri = (link or {}).get("uri")
        if not uri:
            return None
        r = await self.http.get(uri)
        r.raise_for_status()
        return r.content


_TRUNCATED_LOCK = threading.Lock()  # Pillow's "load cut files" switch is global: strict checks wait for it


async def _opens(data: bytes) -> bool:
    """True if Pillow can decode the picture (then a failed reading is not a broken file)."""
    import asyncio

    def check() -> bool:
        try:
            import io

            from PIL import Image

            with _TRUNCATED_LOCK, Image.open(io.BytesIO(data)) as im:
                im.load()
            return True
        except Exception:
            return False

    return await asyncio.to_thread(check)


_MAX_LOST = 0.25  # share of the height that may be missing at the bottom of a cut picture


async def _repair(data: bytes) -> bytes | None:
    """A picture cut at the end of the download (the last rows are missing) -> PNG of what is there, if at most
    _MAX_LOST of the height is lost. A file cut in the middle (most of it grey / black) stays broken: None."""
    import asyncio

    def fix() -> bytes | None:
        try:
            import io

            from PIL import Image, ImageFile

            with _TRUNCATED_LOCK:
                ImageFile.LOAD_TRUNCATED_IMAGES = True
                try:
                    with Image.open(io.BytesIO(data)) as im:
                        im.load()
                        im = im.convert("RGB")
                finally:
                    ImageFile.LOAD_TRUNCATED_IMAGES = False
            w, h = im.size
            px = im.load()
            step = max(1, w // 64)
            fill, lost = None, 0
            for y in range(h - 1, -1, -1):  # the part that was not decoded is one flat colour at the bottom
                row = {px[x, y] for x in range(0, w, step)}
                if len(row) != 1 or (fill is not None and row != fill):
                    break
                fill, lost = row, lost + 1
            if lost > h * _MAX_LOST:
                return None
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return None

    return await asyncio.to_thread(fix)


def _looks_like_image(data: bytes) -> bool:
    return (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:4] == b"GIF8"
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP") or data[4:12] in _HEIC_BRANDS
            or data[:2] == b"BM" or data[:4] in (b"II*\x00", b"MM\x00*"))


def _sniff_mime(data: bytes, mime: str) -> str:
    if data[4:12] in _HEIC_BRANDS:
        return "image/heic"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] == b"GIF8":
        return "image/gif"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:2] == b"BM":
        return "image/bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    return mime if mime in IMAGE_TYPES else "image/jpeg"


async def _decodable(data: bytes, mime: str) -> tuple[bytes, str]:
    """(bytes, mime) the reader can take: PNG / JPEG as they are; HEIC, WebP, GIF, BMP, TIFF -> PNG.

    The type is taken from the first bytes (an iPhone photo often comes as image/jpeg or octet-stream). Raises if
    the picture cannot be decoded (no pillow-heif for HEIC, a broken file): the engine then says it did not open."""
    mime = _sniff_mime(data, mime)
    if mime == "image/jpg" or mime == "image/pjpeg":
        mime = "image/jpeg"
    if mime not in _CONVERT:
        return data, mime
    import asyncio
    return await asyncio.to_thread(_to_png, data, mime), "image/png"


def _to_png(data: bytes, mime: str) -> bytes:
    import io

    from PIL import Image, ImageOps

    if mime in ("image/heic", "image/heif"):
        import pillow_heif  # requirements.txt; without it a HEIC file is reported as not opened

        pillow_heif.register_heif_opener()
    with Image.open(io.BytesIO(data)) as im:
        im.seek(0)  # GIF / TIFF: the first frame
        im = ImageOps.exif_transpose(im).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()


_SECRET = os.urandom(32)  # keys of the stats entries: the same value counts once, and cannot be guessed back
_REF = re.compile(r"ref(?:erence)?\b|réf|referencia|transaction|txn|trx|operation id|order|رقم مرجعي|مرجع|رقم العملية|"
                  r"номер операции|квитанц", re.I)
_PARTY = re.compile(r"^\s*(?:from|sender|sender name|to|receiver|recipient|beneficiary|account name|name|payer|"
                    r"de|à|destinataire|expéditeur|от|кому|отправитель|получатель|من|إلى|الى|المرسل|المستلم|الاسم|"
                    r"surname|given names?|first name|last name|full name|card ?holder|holder|фамилия|имя|отчество|фио|"
                    r"nom|prénoms?|apellidos?|nombre|soyad[ıi]|ad[ıi]|اللقب|الاسم الأول)"
                    r"\s*:?\s+(?P<val>[^\W\d_][^\W\d_'’\-]*(?:[ ][^\W\d_][^\W\d_'’\-]*){0,3})\s*$", re.I | re.M)
# the embossed name on a photo of a bank card: "IVAN PETROV"
_CARDHOLDER = re.compile(r"^\s*([A-Z][A-Z'\-]+(?: [A-Z][A-Z'\-]+){1,2})\s*$", re.M)
_NOT_PERSON: set[str] | None = None


def _is_reference(text: str, value: str) -> bool:
    line = next((ln for ln in text.splitlines() if value in ln), "")
    return bool(_REF.search(line))


def _not_a_person(name: str) -> bool:
    """Payment methods, our site, "deposit" ...: "To: AvaBet deposit" is not a person."""
    global _NOT_PERSON
    if _NOT_PERSON is None:
        from .ner import _SOFT, _brand_words
        _NOT_PERSON = _brand_words() | _SOFT | {"wallet", "transfer", "deposit", "account", "merchant", "agent",
                                                "store", "shop", "company", "ltd", "llc", "valid", "thru", "debit", "credit",
                                                "card", "classic", "gold", "platinum", "world", "business"}
    words = re.findall(r"[^\W_][\w\-]*", name.lower())
    return not words or any(w in _NOT_PERSON for w in words)
