"""A photo without any payment text (a cupcake with a candle) is not a receipt: no invented amounts."""
from __future__ import annotations

from support_bot.core.engine import NOT_RECEIPT_FACT
from support_bot.core.guard import check_reply
from support_bot.privacy import MediaReader
from support_bot.privacy.local_model import NOT_A_RECEIPT, describe_image
from support_bot.privacy.ocr import parse_ocr, tsv_to_text

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_privacy import RECEIPT_OCR

# What Tesseract "reads" on a photo without text: noise with a digit next to "le" (= LE, Egyptian pound)
CUPCAKE_OCR = "ee Table 2 ; |\nWi ae SS ble\n— . ee"

TSV = "\n".join([
    "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext",
    "5\t1\t1\t1\t1\t1\t0\t0\t9\t9\t96.1\tVodafone",
    "5\t1\t1\t1\t1\t2\t0\t0\t9\t9\t95.0\tCash",
    "5\t1\t1\t1\t2\t1\t0\t0\t9\t9\t31.7\tle",
    "5\t1\t1\t1\t2\t2\t0\t0\t9\t9\t12.0\t2",
    "5\t1\t1\t1\t3\t1\t0\t0\t9\t9\t91.0\t1000",
    "5\t1\t1\t1\t3\t2\t0\t0\t9\t9\t90.0\tEGP",
])


def test_ocr_noise_is_not_an_amount():
    info = parse_ocr(CUPCAKE_OCR)
    assert info["kind"] == "photo" and "amount" not in info
    assert describe_image(info) == NOT_A_RECEIPT and "2" not in NOT_A_RECEIPT
    assert describe_image({"kind": "other", "summary": "unreadable"}) == NOT_A_RECEIPT
    assert parse_ocr(RECEIPT_OCR)["amount"] == "1000 EGP"  # a real receipt still works


def test_currency_codes_must_stand_alone():
    assert parse_ocr("Vodafone Cash transfer successful Table 2")["amount"] is None
    assert parse_ocr("Vodafone Cash transfer successful LE 250")["amount"] == "LE 250"


def test_low_confidence_words_are_dropped():
    assert tsv_to_text(TSV, 60) == "Vodafone Cash\n1000 EGP"
    assert tsv_to_text("plain text", 60) == "plain text"


def test_fact_check_catches_an_invented_small_amount():
    problems = check_reply("На скриншоте видна сумма 2 $, похоже, это пополнение.", sources=[NOT_A_RECEIPT]).problems
    assert any("amount" in p for p in problems)
    assert not check_reply("Обычно это занимает 2 минуты.", sources=[]).problems
    assert not check_reply("Вижу чек на 2 $.", sources=["[attached payment receipt: amount: 2 $]"]).problems


class CupcakeReader:
    async def read_image(self, data, mime):
        return parse_ocr(CUPCAKE_OCR)


class Uploads:
    async def get_media_bytes(self, media_id):
        return b"\x89PNG\r\n\x1a\n cupcake"


CUPCAKE = [{"$type": "MediaPhoto", "id": "c1", "mimeType": "image/png", "size": 10}]


def record_compose(h: Harness) -> list:
    calls = []
    compose = h.engine.llm.compose

    async def spy(req):
        calls.append(req)
        return await compose(req)

    h.engine.llm.compose = spy
    return calls


async def test_cupcake_alone_gets_a_polite_no_receipt_reply(h: Harness):
    h.engine.media_reader = MediaReader(Uploads(), CupcakeReader())
    calls = record_compose(h)
    await h.send(set_chat(), msg(None, media=CUPCAKE))
    req = calls[-1]
    assert NOT_RECEIPT_FACT in req.facts and "NOT a receipt" in req.user_text
    assert "2" not in req.user_text.replace(NOT_A_RECEIPT, "")


async def test_cupcake_instead_of_the_receipt_is_not_counted_for_l1(h: Harness):
    h.engine.media_reader = MediaReader(Uploads(), CupcakeReader())
    calls = record_compose(h)
    await h.send(set_chat(), msg("my deposit did not arrive"))
    await h.send(msg("3 days already"))
    await h.send(msg("Vodafone Cash"), msg("1000, yesterday at 8:40"), msg("01001982785"))
    await h.send(msg(None, media=CUPCAKE))
    assert "InvokeOperator" not in h.consultant.types()  # the receipt is asked once more
    assert NOT_RECEIPT_FACT in calls[-1].facts and calls[-1].missing_detail == "receipt"
    assert "receipt" not in (await h.engine.store.get("chat1")).payment.details

    await h.send(msg("I don't have it"))  # then the case goes without it
    note = next(p["text"] for p in h.consultant.for_chat("chat1") if "AI Support Bot -> L1" in (p.get("text") or ""))
    assert "receipt / screenshot: not received" in note
