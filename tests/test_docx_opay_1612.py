"""Retest 11.12 п.6 «DOCX OPay: the wallet number is in the file, the bot asks for it»: the Word file the tester sent
(a written complaint: 5000 naira to the OPay wallet 8059876543, created 27.11.2026 at 10:00, request 991122)."""
from __future__ import annotations

import datetime as dt
import pytest

from support_bot.core.llm import Task
from support_bot.privacy.media import MediaReader
from support_bot.privacy.ocr import OcrReader

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_3011 import Uploads, l1_note, record

TEXT = ("Hello support. My withdrawal of 5000 naira to OPay wallet 8059876543 was created on 27.11.2026 at 10:00 and "
        "still has not arrived. Request number 991122. Please help.")  # the text of the tester's file


def _docx() -> bytes:
    import io

    import docx

    out = io.BytesIO()
    d = docx.Document()
    d.add_paragraph(TEXT)
    d.save(out)
    return out.getvalue()


DOCX = _docx()
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
NOW = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.UTC)


def doc() -> list[dict]:
    return [{"$type": "MediaDocument", "id": "d", "mimeType": WORD, "size": len(DOCX),
             "attributes": [{"$type": "DocumentAttributeFileName", "name": "withdrawal_complaint.docx"}]}]


@pytest.mark.parametrize("country", ["NG", "EG"])  # 16.12: the demo chat was opened as Egypt, OPay is a NG method
@pytest.mark.parametrize("words", [None, "my withdrawal did not arrive"])
async def test_the_word_complaint_is_not_asked_again(h: Harness, words, country):
    h.engine.media_reader = MediaReader(Uploads({"d": DOCX}), OcrReader())
    h.engine._clock = lambda: NOW
    calls = record(h)
    await h.send(set_chat(), msg(words, media=doc(), country=country, language="en"))
    p = (await h.dialogue()).payment
    assert p and p.kind == "withdrawal"
    assert p.details["wallet"] == "ends with 6543 (from the receipt)" and p.details["method"] == "OPay"
    assert p.details["amount"].startswith("5000") and p.details["paid_at"].startswith("27.11.2026")
    assert not [c for c in calls if c.task is Task.COLLECT_PAYMENT_DETAILS]  # nothing asked again
    assert calls[-1].task is Task.HANDOFF and "6543" in l1_note(h)
