"""PDF and Word attachments: read on this server only, the external model gets a redacted description."""
from __future__ import annotations

import io
import zipfile

import pytest

from support_bot.core.llm import Media
from support_bot.privacy import MediaReader, OcrReader, PrivateLLM, Redactor
from support_bot.privacy import documents as docs
from support_bot.privacy.documents import DocumentReader, kind_of
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.ocr import parse_ocr

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_privacy import RECEIPT_OCR, Spy

pdf_ok = pytest.mark.skipif(not docs.pdf_supported(), reason="pypdfium2 / Pillow are not installed")


def make_text_pdf(lines: list[str], pages: int = 1) -> bytes:
    """A minimal valid PDF with a text layer (Helvetica), one page per copy of the lines."""
    objs: list[bytes] = []
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {pages} >>".encode())
    font_id = 3 + 2 * pages
    for _ in range(pages):
        ops = ["BT /F1 12 Tf 50 780 Td 16 TL"]
        for ln in lines:
            ops.append("(" + ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content_id = len(objs) + 2
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {content_id} 0 R "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(b"%d 0 obj\n" % i + body + b"\nendobj\n")
    xref = out.tell()
    out.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for off in offsets:
        out.write(b"%010d 00000 n \n" % off)
    out.write(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref))
    return out.getvalue()


def make_scan_pdf(pages: int = 1) -> bytes:
    from PIL import Image

    imgs = [Image.new("L", (600, 800), color=255) for _ in range(pages)]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:])
    return buf.getvalue()


def make_docx(paragraphs: list[str], pictures: list[bytes] = ()) -> bytes:
    body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{p.replace("&", "&amp;").replace("<", "&lt;")}'
                   f"</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                                        f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
        for i, pic in enumerate(pictures):
            z.writestr(f"word/media/image{i + 1}.png", pic)
    return buf.getvalue()


class ReceiptPicture:
    """A local reader stub: every picture is the Vodafone Cash receipt, texts go through the OCR rules."""

    def __init__(self):
        self.images = 0

    async def read_image(self, data, mime):
        self.images += 1
        assert mime == "image/png" and data[:4] == b"\x89PNG"
        return parse_ocr(RECEIPT_OCR)


def test_kind_of_by_mime_name_and_bytes():
    assert kind_of("application/pdf", None) == "pdf"
    assert kind_of("application/octet-stream", "Receipt.PDF") == "pdf"
    assert kind_of(docs.DOCX_MIME, None) == "docx" and kind_of(None, "check.docx") == "docx"
    assert kind_of("application/msword", None) == "doc"
    assert kind_of(None, None, b"%PDF-1.7 ...") == "pdf"
    assert kind_of(None, None, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest") == "doc"
    assert kind_of("image/png", "x.png", b"\x89PNG") is None


@pdf_ok
async def test_text_pdf_is_read_locally_without_rendering():
    reader = ReceiptPicture()
    info = await DocumentReader(reader).read(make_text_pdf(RECEIPT_OCR.splitlines()[:1] + [
        "Transfer successful", "Amount: 1000 EGP", "From: 01001982785", "Date: 15/11/2026 08:40",
        "Reference: 0247813366"]), "pdf")
    assert reader.images == 0  # the text layer was enough
    assert info["kind"] == "payment_receipt" and info["method"] == "Vodafone Cash" and info["amount"] == "1000 EGP"
    assert info["summary"] == "payment receipt (PDF, text)" and info["sender_last4"] == "2785"


@pdf_ok
async def test_scanned_pdf_pages_go_through_the_picture_reader_with_a_page_limit():
    reader = ReceiptPicture()
    info = await DocumentReader(reader, max_pages=2).read(make_scan_pdf(pages=5), "pdf")
    assert reader.images == 1  # the first page is already a receipt
    assert info["kind"] == "payment_receipt" and "scanned page" in info["summary"]

    class Nothing:
        calls = 0

        async def read_image(self, data, mime):
            Nothing.calls += 1
            return {"kind": "other", "summary": "unreadable"}

    info = await DocumentReader(Nothing(), max_pages=2).read(make_scan_pdf(pages=5), "pdf")
    assert describe_image(info).startswith("photo: NOT a receipt")
    assert Nothing.calls == 2  # never more than DOC_MAX_PAGES pages


@pdf_ok
async def test_broken_or_slow_pdf_does_not_break_the_turn():
    assert await DocumentReader(ReceiptPicture()).read(b"%PDF-1.4 garbage", "pdf") is None

    class Slow:
        async def read_image(self, data, mime):
            import asyncio
            await asyncio.sleep(5)

    assert await DocumentReader(Slow(), timeout=0.3).read(make_scan_pdf(), "pdf") is None


async def test_docx_text_and_pictures():
    info = await DocumentReader(ReceiptPicture()).read(make_docx(RECEIPT_OCR.splitlines()), "docx")
    assert info["kind"] == "payment_receipt" and info["summary"] == "payment receipt (Word, text)"

    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 4096
    reader = ReceiptPicture()
    info = await DocumentReader(reader).read(make_docx(["My receipt:"], [png]), "docx")
    assert reader.images == 1 and "picture inside" in info["summary"]


async def test_local_model_reads_the_text_when_it_is_there():
    class Model(ReceiptPicture):
        async def read_text(self, text):
            assert "Vodafone" in text
            return {"kind": "payment_receipt", "summary": "Vodafone Cash receipt", "amount": "1000 EGP"}

    info = await DocumentReader(Model()).read(make_docx(RECEIPT_OCR.splitlines()), "docx")
    assert info["summary"] == "Vodafone Cash receipt (Word, text)"


@pdf_ok
async def test_media_reader_reads_pdf_and_word_but_skips_other_files():
    files = {"p": make_text_pdf(["Vodafone Cash", "Transfer successful", "Amount: 1000 EGP",
                                 "From: 01001982785"]),
             "w": make_docx(RECEIPT_OCR.splitlines()), "z": b"PK\x03\x04 some zip"}

    class Uploads:
        async def get_media_bytes(self, media_id):
            return files[media_id]

    lines = await MediaReader(Uploads(), ReceiptPicture()).describe((
        Media("p", "application/pdf", "check.pdf"), Media("w", "application/octet-stream", "check.docx"),
        Media("z", "application/zip", "x.zip")))
    assert len(lines) == 2 and "(PDF, text)" in lines[0] and "(Word, text)" in lines[1]
    assert all("01001982785" not in x and "0247813366" not in x for x in lines)


@pdf_ok
async def test_pdf_receipt_in_the_dialogue_reaches_l1_and_only_a_description_goes_out():
    pdf = make_text_pdf(["Vodafone Cash", "Transfer successful", "Amount: 1000 EGP", "To: 01098765432",
                         "From: 01001982785", "Date: 15/11/2026 08:40", "Reference: 0247813366"])

    class Uploads:
        async def get_media_bytes(self, media_id):
            return pdf

    h = Harness()
    spy = Spy()
    h.engine.llm = PrivateLLM(spy, Redactor(secret=b"k"))
    h.engine.media_reader = MediaReader(Uploads(), ReceiptPicture())
    await h.send(set_chat(), msg("deposit not arrived", media=[{
        "$type": "MediaDocument", "id": "r1", "mimeType": "application/pdf", "size": len(pdf),
        "attributes": [{"$type": "DocumentAttributeFileName", "name": "receipt.pdf"}]}]))
    seen = " ".join(spy.seen)
    assert "Vodafone Cash" in seen and "1000 EGP" in seen and "PDF" in seen
    for secret in ("01001982785", "01098765432", "0247813366"):
        assert secret not in seen


@pdf_ok
async def test_pdf_receipt_is_marked_as_received_on_the_l1_card(h: Harness):
    pdf = make_text_pdf(["Vodafone Cash", "Transfer successful", "Amount: 1000 EGP", "From: 01001982785"])

    class Uploads:
        async def get_media_bytes(self, media_id):
            return pdf

    h.engine.media_reader = MediaReader(Uploads(), ReceiptPicture())
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Vodafone Cash"), msg("1000, yesterday at 8:40"), msg("01001982785"))
    await h.send(msg(None, media=[{"$type": "MediaDocument", "id": "r1", "mimeType": "application/pdf",
                                   "size": len(pdf), "attributes": [{"$type": "DocumentAttributeFileName",
                                                                     "name": "receipt.pdf"}]}]))
    assert h.consultant.types("chat1")[-1] == "InvokeOperator"
    note = h.consultant.for_chat("chat1")[-3]["text"]
    assert "receipt: received (attached in the chat, PDF)" in note


@pdf_ok
@pytest.mark.skipif(not OcrReader.available(), reason="tesseract is not installed")
async def test_real_ocr_on_a_scanned_pdf_receipt():
    from pathlib import Path

    from PIL import Image

    buf = io.BytesIO()
    Image.open(Path(__file__).parent / "data_receipt.png").convert("RGB").save(buf, format="PDF", resolution=150)
    info = await DocumentReader(OcrReader(langs="eng")).read(buf.getvalue(), "pdf")
    assert info["method"] == "Vodafone Cash" and info["amount"] == "1000 EGP"


async def test_old_doc_goes_through_antiword(monkeypatch):
    async def antiword(self, data):
        assert data.startswith(b"\xd0\xcf\x11\xe0")
        return RECEIPT_OCR

    monkeypatch.setattr(DocumentReader, "_antiword", antiword)
    info = await DocumentReader(ReceiptPicture()).read(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1...", "doc")
    assert info["kind"] == "payment_receipt" and info["summary"] == "payment receipt (Word, text)"


def test_arabic_receipt_status_and_sender_read_right_to_left():
    # what Tesseract gives for an Arabic receipt: the number before "من:", the status as "بنجاح"
    text = ("Vodafone Cash\nإيصال تحويل‎\nتم التحويل بنجاح‎\n1000 EGP المبلغ:‎\n"
            "01001982785 من:‎\nAvaBet إلى:‎\n30/11/2026 التاريخ:‎\n15:40 الوقت:‎")
    info = parse_ocr(text)
    assert info["kind"] == "payment_receipt" and info["status"] == "successful"
    assert info["amount"] == "1000 EGP" and info["sender_last4"] == "2785"
    assert "01001982785" not in str(info)
