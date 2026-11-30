"""Screenshots, PDF and Word files are read on this server only; the external model gets a redacted description."""
from __future__ import annotations

import logging
from typing import Any

import httpx

from ..core.llm import Media
from .documents import DocumentReader, kind_of
from .local_model import NOT_A_RECEIPT, NOT_RECEIPT_KINDS, describe_image

log = logging.getLogger(__name__)

MAX_BYTES = 8 * 1024 * 1024
IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp", "image/gif", "image/heic")


class Seen(str):
    """A description for the external model (a plain str) that also remembers what the file looked like."""

    kind: str = "other"

    def __new__(cls, text: str, kind: str):
        obj = super().__new__(cls, text)
        obj.kind = kind
        return obj

    @property
    def is_receipt_like(self) -> bool:
        """False for a photo without any payment text: it must not count as the receipt for L1."""
        return self.kind not in NOT_RECEIPT_KINDS


class MediaReader:
    def __init__(self, consultant: Any, local: Any, http: httpx.AsyncClient | None = None,
                 image_size: str | None = None):
        self.consultant = consultant  # get_download_link(media_id, image_size)
        self.local = local  # LocalModel (vision model) or OcrReader: anything with read_image(bytes, mime)
        self.http = http or httpx.AsyncClient(timeout=20.0, follow_redirects=True)
        self.image_size = image_size
        self.documents = DocumentReader(local)

    async def describe(self, media: tuple[Media, ...]) -> list[Seen]:
        """One line per readable picture / PDF / Word file; anything else is skipped (the engine asks for text)."""
        out = []
        for m in media[:3]:
            mime = (m.mime_type or "").lower()
            doc = kind_of(mime, m.file_name)
            if not doc and mime and mime not in IMAGE_TYPES and mime != "application/octet-stream":
                continue
            try:
                data = await self._download(m, document=bool(doc))
                if not data or len(data) > MAX_BYTES:
                    continue
                doc = doc or kind_of(None, None, data)  # no MIME type / octet-stream: look at the first bytes
                if doc:
                    info = await self.documents.read(data, doc)
                elif mime == "application/octet-stream" and not _looks_like_image(data):
                    continue
                else:
                    info = await self.local.read_image(data, mime if mime in IMAGE_TYPES else "image/jpeg")
            except Exception as exc:  # noqa: BLE001 - a broken file must not break the turn
                log.warning("cannot read media %s: %s", m.id, exc)
                continue
            text = describe_image(info)
            if text:
                out.append(Seen(text, "photo" if text == NOT_A_RECEIPT else str((info or {}).get("kind") or "other")))
        return out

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


def _looks_like_image(data: bytes) -> bool:
    return (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:4] == b"GIF8"
            or (data[:4] == b"RIFF" and data[8:12] == b"WEBP") or data[4:12] in (b"ftypheic", b"ftypmif1"))
