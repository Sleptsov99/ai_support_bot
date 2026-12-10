"""Personal data detection on /admin/stats: kinds, detectors, NER time; masked hints only, never the values."""
from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import pytest

from support_bot import monitoring
from support_bot.core.llm import AnalyzeRequest, FakeLLM, Media
from support_bot.monitoring import Monitor, begin_turn
from support_bot.privacy import (
    MediaReader,
    OcrReader,
    PrivateLLM,
    PrivateTranslator,
    Redactor,
)
from support_bot.privacy.documents import pdf_supported
from support_bot.privacy.ner import NerDetector
from support_bot.privacy.redact import Found, mask_value

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

CARD = "4111 1111 1111 1111"


class StubNer:
    def __init__(self, found: dict[str, list[Found]]):
        self.found = found

    async def find(self, text):
        return [f for key, fs in self.found.items() if key in text for f in fs]


def test_masked_hints_never_show_the_value():
    assert mask_value("CARD", CARD) == "****1111"
    assert mask_value("NUMBER", "+20 100 198 2785") == "****2785"
    assert mask_value("NAME", "Иванов Пётр") == "И*** П***"
    assert mask_value("ADDRESS", "ул. Ленина, д. 15") == "у*** Л*** д*** ##"
    assert mask_value("EMAIL", "ivan.petrov@gmail.com") == "i***@g***.com"
    assert mask_value("DOC", "4510 123456") == "********56"
    assert mask_value("SECRET", "1234") == "***"
    red = Redactor(secret=b"k")
    out = red.redact(f"меня зовут Иван Петров, карта {CARD}, cvv 123")
    kinds = {k: d for _, k, d in red.last}
    assert kinds == {"NAME": "regex", "CARD": "regex", "SECRET": "regex"}
    preview = red.preview(out)
    assert "[NAME И*** П***]" in preview and "[CARD ****1111]" in preview and "[SECRET ***]" in preview
    assert "Иван" not in preview and "4111" not in preview.replace("****1111", "") and "123" not in preview


async def test_turn_records_what_was_masked_and_by_whom():
    stats = begin_turn()
    ner = StubNer({"Juma": [Found("NAME", "Juma Mwangi", source="ner/spacy-xx")]})
    llm = PrivateLLM(FakeLLM(), Redactor(secret=b"k"), ner=ner)
    text = (f"mimi ni Juma Mwangi, kadi {CARD}\n"
            "[attached Vodafone Cash receipt, 1000 EGP, wallet 01001982785, status: successful]")
    await llm.analyze(AnalyzeRequest(text=text))
    t = PrivateTranslator(_Echo(), llm.r, finder=llm.finder)
    await t.to_pivot(text, "en")  # the same text again: counted once
    got = {(e["kind"], e["detector"], e["origin"], e["masked"]) for e in stats.pii.values()}
    assert got == {("NAME", "ner/spacy-xx", "message", "J*** M***"), ("CARD", "regex", "message", "****1111"),
                   ("NUMBER", "regex", "attachment", "****2785")}
    assert all("value" not in e for e in stats.pii.values())
    assert "Juma" not in stats.pii_text and "[NAME J*** M***]" in stats.pii_text
    assert "01001982785" not in json.dumps(stats.fields(), ensure_ascii=False)


class _Echo:
    async def to_pivot(self, text, pivot, hint_language=None):
        return text, "sw"


async def test_ner_time_and_timeouts_go_to_the_turn():
    d = NerDetector(spacy_models={}, natasha=False, onnx_dir=None, timeout=0.05)
    d.start().result()
    stats = begin_turn()
    await d.find("I live at Baker Street 12")
    d.find_sync = lambda text, lang=None: time.sleep(0.3) or []  # type: ignore[method-assign]
    assert await d.find("Hi, I am John Smith") == []
    assert stats.ner_runs == 2 and stats.ner_timeouts == 1 and stats.ner_ms > 0
    d.close()


def _turn(mon: Monitor, pii: list[dict], ner_ms: float | None = None, timeouts: int = 0) -> None:
    mon.turn({"chat_id": "c", "pii": pii, "pii_text": "x", "ner_runs": 1 if ner_ms is not None else 0,
              "ner_ms": ner_ms, "ner_timeouts": timeouts, "ner_errors": 0, "ner_not_ready": 0})


def test_stats_aggregate_and_raw_values_stay_out_of_files(tmp_path):
    e_card = {"kind": "CARD", "detector": "regex", "origin": "message", "masked": "****1111", "token": "[CARD_1]",
              "value": CARD}
    e_name = {"kind": "NAME", "detector": "ner/natasha", "origin": "message", "masked": "И*** П***",
              "token": "[NAME_2]", "value": "Иван Петров"}
    for raw in (False, True):
        mon = Monitor(log_dir=tmp_path / str(raw), pii_raw=raw)
        _turn(mon, [dict(e_card), dict(e_name)], ner_ms=12)
        _turn(mon, [], ner_ms=40, timeouts=1)
        _turn(mon, [])
        s = mon.stats()["pii"]
        assert s["turns_with"] == 1 and s["found"] == 2
        assert dict(s["by_kind"]) == {"CARD": 1, "NAME": 1} and dict(s["by_detector"]) == {"regex": 1, "ner": 1}
        assert s["ner"]["turns"] == 2 and s["ner"]["ms"]["max"] == 40 and s["ner"]["timeouts"] == 1
        assert s["ner"]["rules_only_turns"] == 1
        files = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / str(raw)).glob("*.jsonl"))
        assert "Иван" not in files and "4111" not in files and "И*** П***" in files
        in_memory = mon.snapshot()["recent_turns"][-1]["pii"]
        assert ("value" in in_memory[0]) is raw
        assert mon.snapshot()["privacy"]["raw_values"] is raw


async def test_stats_page_shows_pii_of_a_real_turn(monkeypatch):
    mon = Monitor()
    monkeypatch.setattr(monitoring, "MONITOR", mon)
    monkeypatch.setattr("support_bot.dispatcher.MONITOR", mon)
    monkeypatch.setattr("support_bot.privacy.gateway.MONITOR", mon)
    h = Harness()
    red = Redactor(secret=b"k")
    h.engine.llm = PrivateLLM(FakeLLM(), red, ner=StubNer({"Mwangi": [Found("NAME", "Juma Mwangi", "ner/onnx")]}))
    h.engine.restore = red.restore
    await h.send(set_chat(), msg(f"deposit not arrived, I am Juma Mwangi, card {CARD}"))
    last = mon.snapshot()["recent_turns"][0]
    assert {(e["kind"], e["detector"]) for e in last["pii"]} == {("NAME", "ner/onnx"), ("CARD", "regex")}
    assert "Juma" not in json.dumps(last["pii"], ensure_ascii=False) and "[NAME J*** M***]" in last["pii_text"]
    page = (await _page()).text
    assert "Персональные данные" in page


async def _page() -> httpx.Response:
    from support_bot.demo.server import create_demo_app
    app = create_demo_app(seed=1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.get("/admin/stats")


def test_log_texts_masked_shows_the_text_the_model_saw():
    mon = Monitor(texts_masked=True)
    mon.turn({"chat_id": "c", "user_text": "я Иван Петров", "pii_text": "я [NAME И*** П***]", "pii": []})
    mon.turn({"chat_id": "c", "user_text": "привет", "pii_text": None, "pii": []})
    turns = mon.snapshot()["recent_turns"]
    assert turns[1]["user_text"] == "я [NAME И*** П***]" and turns[0]["user_text"] == "привет"


# ------------------------------------------------------------------ attachments: screenshots, PDF, Word

RECEIPTS = Path(__file__).parent / "receipts"
MIME = {".png": "image/png", ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


class _Files:
    def __init__(self, files: dict[str, bytes]):
        self.files = files

    async def get_media_bytes(self, media_id):
        return self.files[media_id]


async def _read(reader, data: bytes, name: str, ner=None):
    stats = begin_turn()
    seen = await MediaReader(_Files({name: data}), reader, ner=ner).describe(
        (Media(name, MIME[Path(name).suffix], name),))
    return seen, stats


@pytest.mark.parametrize("name,detector", [
    ("01_vodafone_success_en.png", "ocr/regex"), ("02_vodafone_success_ar.png", "ocr/regex"),
    ("03_vodafone_failed_en.png", "ocr/regex"), ("04_vodafone_success.pdf", "pdf_text/regex"),
    ("05_vodafone_success.docx", "docx_text/regex")])
async def test_sender_number_on_test_receipts_is_counted(name, detector):
    if name.endswith(".png") and not OcrReader.available():
        pytest.skip("tesseract is not installed")
    if name.endswith(".pdf") and not pdf_supported():
        pytest.skip("pypdfium2 is not installed")
    seen, stats = await _read(OcrReader(), (RECEIPTS / name).read_bytes(), name)
    assert seen and "01001982785" not in seen[0] and "sender ends with: 2785" in seen[0]
    got = [(e["kind"], e["detector"], e["origin"], e["masked"]) for e in stats.pii.values()]
    # the sender's wallet, once; the transaction reference (TST-0000-4417) is not personal data
    assert got == [("NUMBER", detector, "attachment", "****2785")]
    assert "01001982785" not in json.dumps(stats.fields()) and "_text" not in seen[0]


class _TextReader:
    """Like OcrReader.read_image, without tesseract: the "OCR text" is given."""

    def __init__(self, text: str):
        self.text = text

    async def read_image(self, data, mime):
        from support_bot.privacy.ocr import parse_ocr
        return {**parse_ocr(self.text), "_text": self.text, "_source": "ocr"}


async def test_names_cards_documents_on_attachments_are_counted_but_not_sent():
    text = ("Vodafone Cash\nTransfer receipt\nTransfer successful\nAmount: 1000 EGP\nFrom: Ahmed Mohamed Hassan\n"
            "To: AvaBet deposit\nSender number: 01001982785\nReference: 0247813366\nE-mail: ahmed.h@gmail.com")
    seen, stats = await _read(_TextReader(text), PNG, "r.png")
    got = {(e["kind"], e["detector"], e["masked"]) for e in stats.pii.values()}
    assert got == {("NAME", "ocr/rule", "A*** M*** H***"), ("NUMBER", "ocr/regex", "****2785"),
                   ("EMAIL", "ocr/regex", "a***@g***.com")}
    assert "Ahmed" not in seen[0] and "Ahmed" not in json.dumps(stats.fields())

    card = "Bank card\n4111 1111 1111 1111\nVALID THRU 12/28\nIVAN PETROV"
    seen, stats = await _read(_TextReader(card), PNG, "c.png")
    assert "bank card" in seen[0] and "4111" not in seen[0]
    assert {(e["kind"], e["detector"], e["masked"]) for e in stats.pii.values()} == {
        ("CARD", "ocr/regex", "****1111"), ("NAME", "ocr/rule", "I*** P***")}

    passport = "PASSPORT\nSurname: PETROV\nGiven names: IVAN\nDate of birth 01.02.1990\nPassport No 4510 123456"
    seen, stats = await _read(_TextReader(passport), PNG, "p.png")
    assert "identity document" in seen[0] and "PETROV" not in seen[0]
    assert {(e["kind"], e["masked"]) for e in stats.pii.values()} == {
        ("DOC", "********56"), ("NAME", "P***"), ("NAME", "I***")}


async def test_vision_model_reports_kinds_and_last_digits_only():
    class Vision:
        async def read_image(self, data, mime):
            return {"kind": "payment_receipt", "summary": "Vodafone Cash receipt", "sender_last4": "2785",
                    "pii": [{"kind": "NAME", "last4": None}, {"kind": "number", "last4": "2785"}],
                    "_source": "local_model"}

    _, stats = await _read(Vision(), PNG, "v.png")
    got = {(e["kind"], e["detector"], e["masked"]) for e in stats.pii.values()}
    assert got == {("NAME", "local_model", "***"), ("NUMBER", "local_model", "****2785")}

    class CardPhoto:
        async def read_image(self, data, mime):
            return {"kind": "bank_card", "summary": "a bank card", "_source": "local_model"}

    _, stats = await _read(CardPhoto(), PNG, "c.png")
    assert [(e["kind"], e["masked"]) for e in stats.pii.values()] == [("CARD", "****")]


async def test_raw_value_of_an_attachment_only_with_the_flag(monkeypatch):
    mon = Monitor(pii_raw=True)
    monkeypatch.setattr("support_bot.privacy.media.MONITOR", mon)
    _, stats = await _read(_TextReader("Vodafone Cash receipt\nFrom: 01001982785\nsuccessful"), PNG, "r.png")
    assert [e.get("value") for e in stats.pii.values()] == ["01001982785"]


async def test_attachment_pii_reaches_the_stats_page(monkeypatch):
    mon = Monitor()
    monkeypatch.setattr(monitoring, "MONITOR", mon)
    monkeypatch.setattr("support_bot.dispatcher.MONITOR", mon)
    h = Harness()
    red = Redactor(secret=b"k")
    h.engine.llm = PrivateLLM(FakeLLM(), red)
    h.engine.media_reader = MediaReader(
        _Files({"r1": PNG}), _TextReader("Vodafone Cash receipt\nFrom: 01001982785\nTransfer successful"))
    await h.send(set_chat(), msg("deposit not arrived", media=[{
        "$type": "MediaPhoto", "id": "r1", "mimeType": "image/png", "size": len(PNG)}]))
    last = mon.snapshot()["recent_turns"][0]
    assert [(e["kind"], e["origin"], e["masked"]) for e in last["pii"]] == [("NUMBER", "attachment", "****2785")]
    s = mon.stats()["pii"]
    assert s["from_attachments"] == 1 and dict(s["by_detector"]) == {"ocr": 1}


PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64
