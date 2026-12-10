"""PDF and Word attachments (bank receipts, statements) are read on this server only, like screenshots.

* PDF with a text layer: the text of the first pages is extracted locally (pdfium).
* Scanned PDF (no text layer, or the text says nothing about a payment): the first pages are rendered to PNG.
* Word .docx: the text (word/document.xml) and the embedded pictures (word/media/*) are taken from the file locally.
* Word .doc (old binary format): the text is extracted by ``antiword`` if it is installed (it is in the Docker image).

The text is read by the same reader as a screenshot: ``read_text`` of the local model if there is one, else the OCR
rules ``parse_ocr``; pictures go through ``read_image`` (local vision model or Tesseract). The file and its text
never leave the server: the external model gets only the short redacted description built by ``describe_image``.

Limits: DOC_MAX_PAGES (default 3) PDF pages / Word pictures, DOC_TIMEOUT (default 30 s) for the whole file.
PDF needs ``pypdfium2`` + ``Pillow`` (requirements.txt); .docx needs nothing; without them the file is skipped.
"""
from __future__ import annotations

import asyncio
import html
import io
import logging
import os
import re
import shutil
import threading
import zipfile
from typing import Any

from .ocr import parse_ocr

log = logging.getLogger(__name__)

PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
DOC_MIME = "application/msword"
DOCUMENT_TYPES = (PDF_MIME, DOCX_MIME, DOC_MIME)

MIN_TEXT_CHARS = 30  # fewer letters/digits = a scan / a picture pasted into Word: read the pictures
MAX_SIDE_PX = 2000  # rendered PDF page, long side
MAX_XML_BYTES = 20 * 1024 * 1024  # unpacked document.xml (zip bomb guard)
MAX_PICTURE_BYTES = 8 * 1024 * 1024
_PICTURE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                  ".webp": "image/webp"}
_LOCK = threading.Lock()  # pdfium is not thread-safe


def pdf_supported() -> bool:
    try:
        import PIL  # noqa: F401
        import pypdfium2  # noqa: F401
    except ImportError:
        return False
    return True


def doc_supported() -> bool:
    return shutil.which("antiword") is not None


def kind_of(mime: str | None, file_name: str | None, data: bytes | None = None) -> str | None:
    """'pdf' | 'docx' | 'doc' | None, by MIME type, file name or the first bytes."""
    mime, name = (mime or "").lower(), (file_name or "").lower()
    if mime in (PDF_MIME, "application/x-pdf", "application/acrobat", "applications/pdf", "text/pdf") \
            or name.endswith(".pdf"):
        return "pdf"
    if mime == DOCX_MIME or name.endswith(".docx"):
        return "docx"
    if mime == DOC_MIME or name.endswith(".doc"):
        return "doc"
    if data:
        if data[:1024].lstrip().startswith(b"%PDF-"):
            return "pdf"
        if data[:2] == b"PK" and b"word/" in data[:4096]:
            return "docx"
        if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            return "doc"
    return None


# ------------------------------------------------------------------ extraction (sync, CPU, in a thread)

def extract_pdf(data: bytes, max_pages: int, render: bool | None = None) -> tuple[str, list[bytes]]:
    """(text of the first pages, PNGs of the first pages). render=None: render only if there is no text layer."""
    import pypdfium2 as pdfium

    with _LOCK:
        pdf = pdfium.PdfDocument(data)  # raises PdfiumError on a broken or password-protected file
        try:
            n = min(len(pdf), max_pages)
            texts = []
            for i in range(n):
                page = pdf[i]
                tp = page.get_textpage()
                texts.append(tp.get_text_range())
                tp.close()
                page.close()
            text = "\n".join(texts).replace("\r", "\n")
            if render is None:
                render = _letters(text) < MIN_TEXT_CHARS
            images = []
            for i in range(n if render else 0):
                page = pdf[i]
                w, h = page.get_size()  # points, 1/72 inch
                bitmap = page.render(scale=min(300 / 72, MAX_SIDE_PX / max(w, h, 1)))  # <= 300 dpi, <= 2000 px
                buf = io.BytesIO()
                bitmap.to_pil().convert("L").save(buf, format="PNG")
                images.append(buf.getvalue())
                bitmap.close()
                page.close()
            return text, images
        finally:
            pdf.close()


def extract_docx(data: bytes, max_pictures: int) -> tuple[str, list[tuple[bytes, str]]]:
    """(text, [(picture, mime)]) of a .docx. Regexes instead of an XML parser: no entities, no network."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > MAX_XML_BYTES:
            raise ValueError("document.xml is too large")
        xml = z.read(info).decode("utf-8", errors="replace")
        xml = re.sub(r"</w:p>|<w:br[^>]*/>|<w:tab[^>]*/>", "\n", xml)
        text = html.unescape("".join(_docx_runs(xml)))
        pictures = []
        for zi in sorted(z.infolist(), key=lambda x: x.filename):
            ext = os.path.splitext(zi.filename.lower())[1]
            if not zi.filename.startswith("word/media/") or ext not in _PICTURE_TYPES:
                continue
            if zi.file_size > MAX_PICTURE_BYTES or zi.file_size < 2048:  # skip logos / icons and huge files
                continue
            pictures.append((z.read(zi), _PICTURE_TYPES[ext]))
            if len(pictures) >= max_pictures:
                break
    return text, pictures


def _docx_runs(xml: str) -> list[str]:
    """Text runs and paragraph breaks, in order."""
    return [m.group(1) if m.group(1) is not None else "\n"
            for m in re.finditer(r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>|(\n)", xml)]


def _letters(text: str) -> int:
    return len(re.sub(r"\W", "", text or ""))


# ------------------------------------------------------------------ reading

def _score(info: dict | None) -> int:
    """0 unreadable, 1 something, 2 clearly a receipt / error / withdrawal / document."""
    if not info:
        return -1
    kind = str(info.get("kind") or "other")
    if kind in ("photo", "document") or (kind == "other" and str(info.get("summary") or "").lower().startswith(
            "unreadable")):
        return 0
    return 1 if kind in ("other", "chat_screenshot") else 2


class DocumentReader:
    def __init__(self, local: Any, max_pages: int | None = None, timeout: float | None = None):
        self.local = local  # LocalModel or OcrReader: read_image(bytes, mime), optionally read_text(str)
        self.max_pages = max_pages or int(os.environ.get("DOC_MAX_PAGES", "3"))
        self.timeout = timeout or float(os.environ.get("DOC_TIMEOUT", "30"))

    async def read(self, data: bytes, kind: str) -> dict | None:
        """The same dict as read_image (kind, summary, method, amount...) or None. Never raises on a bad file."""
        try:
            return await asyncio.wait_for(self._read(data, kind), self.timeout)
        except asyncio.TimeoutError:
            log.warning("%s not read: longer than %.0fs", kind, self.timeout)
        except Exception as exc:  # noqa: BLE001 - a broken / encrypted file must not break the turn
            log.warning("%s not read: %s", kind, exc)
        return None

    async def _read(self, data: bytes, kind: str) -> dict | None:
        if kind == "pdf":
            text, pages = await asyncio.to_thread(extract_pdf, data, self.max_pages)
            pictures = [(p, "image/png") for p in pages]
        elif kind == "docx":
            text, pictures = await asyncio.to_thread(extract_docx, data, self.max_pages)
        elif kind == "doc":
            text, pictures = await self._antiword(data), []
        else:
            return None
        label = {"pdf": "PDF", "docx": "Word", "doc": "Word"}[kind]
        best = None
        if _letters(text) >= MIN_TEXT_CHARS:
            best = _mark(await self._read_text(text), f"{label}, text")
            if best is not None:  # the text stays here: MediaReader counts its personal data for /admin/stats
                best["_text"], best["_source"] = text, f"{kind}_text"
        if (best or {}).pop("final", None):  # a statement without operations: its pages are not read as pictures
            return best
        if _score(best) < 2 and kind == "pdf" and not pictures and best is not None:
            # a text layer that says nothing (e.g. only a bank header): the receipt itself may be a picture
            _, pages = await asyncio.to_thread(extract_pdf, data, self.max_pages, True)
            pictures = [(p, "image/png") for p in pages]
        if _score(best) < 2:
            for pic, mime in pictures:  # stop at the first picture that is clearly a receipt / error / document
                info = _mark(await self.local.read_image(pic, mime),
                             f"{label}, {'scanned page' if kind == 'pdf' else 'picture inside'}")
                if info is not None:
                    inner = info.get("_source")
                    info["_source"] = f"{kind}_{'scan' if kind == 'pdf' else 'picture'}" + (
                        "+local_model" if inner == "local_model" else "")
                if _score(info) > _score(best):
                    best = info
                if _score(best) >= 2:
                    break
        return best

    async def _read_text(self, text: str) -> dict | None:
        read_text = getattr(self.local, "read_text", None)
        info = await read_text(text) if read_text is not None else None
        if _score(info) <= 0:  # no local model or it failed: the OCR rules work on any text
            info = parse_ocr(text)
        return info

    async def _antiword(self, data: bytes) -> str:
        if not doc_supported():
            raise RuntimeError("antiword is not installed, .doc is not read")
        proc = await asyncio.create_subprocess_exec(
            "antiword", "-w", "0", "-", stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await proc.communicate(data)
        except asyncio.CancelledError:
            proc.kill()
            raise
        if proc.returncode != 0:
            raise RuntimeError(err.decode(errors="replace")[:200])
        return out.decode(errors="replace")


def _mark(info: dict | None, how: str) -> dict | None:
    if not info:
        return None
    info = dict(info)
    if str(info.get("kind")) == "photo" and how.endswith(", text"):  # text, but nothing about a payment
        return {"kind": "document", "summary": f"text without payment details ({how})"}
    summary = str(info.get("summary") or "").strip()
    if not summary.lower().startswith("unreadable"):
        info["summary"] = f"{summary.replace(' (read by OCR)', '')} ({how})".strip()
    return info
