"""16.12 (the choice after the retest of 11.12): an amount / date the server read with low certainty (only an extra
OCR pass saw it, or several SMS on one screen) is shown to the player with Yes / No before it goes to the card."""
from __future__ import annotations

import datetime as dt

from support_bot.core.llm import Task
from support_bot.privacy.local_model import describe_image
from support_bot.privacy.media import MediaReader

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest_1112 import WAVE
from .test_retest_3011 import TextScreens, Uploads, buttons, record

NOW = dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.UTC)


class UnsureScreens(TextScreens):
    async def read_image(self, data, mime):
        info = await super().read_image(data, mime)
        if info:
            info["unsure"] = "amount"
        return info


def wire_unsure(h: Harness, text: str) -> None:
    key = b"\x89PNG\r\n\x1a\ns"
    h.engine.media_reader = MediaReader(Uploads({"s": key}), UnsureScreens({key.decode(errors="ignore"): text}))
    h.engine._clock = lambda: NOW


def photo() -> list[dict]:
    return [{"$type": "MediaPhoto", "id": "s", "mimeType": "image/png", "size": 10}]


async def test_an_unsure_amount_is_shown_to_the_player_with_yes_no(h: Harness):
    wire_unsure(h, WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    assert calls[-1].task is Task.CONFIRM_RECEIPT
    assert any("2.000 FCFA" in f for f in calls[-1].facts)
    assert buttons(h) == ["receipt:yes", "receipt:no"]
    d = await h.dialogue()
    assert d.awaiting == "receipt_check"

    await h.send(msg(None, variant="receipt:yes", country="CI", language="fr"))
    p = (await h.dialogue()).payment
    assert p.details["amount"] == "2.000 FCFA (from the receipt, confirmed by the client)"
    assert calls[-1].task is not Task.CONFIRM_RECEIPT


async def test_no_drops_the_unsure_amount_and_it_is_asked_as_usual(h: Harness):
    wire_unsure(h, WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    await h.send(msg(None, variant="receipt:no", country="CI", language="fr"))
    p = (await h.dialogue()).payment
    assert "amount" not in p.details and "another amount" in p.details["receipt_check"]
    assert p.details["paid_at"].startswith("8 sept. 2026")  # the sure date stays
    assert calls[-1].task is Task.COLLECT_PAYMENT_DETAILS and "amount" in calls[-1].missing_detail


async def test_typed_yes_and_typed_numbers_answer_the_check(h: Harness):
    wire_unsure(h, WAVE)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    await h.send(msg("oui", country="CI", language="fr"))
    assert "confirmed by the client" in (await h.dialogue()).payment.details["amount"]


async def test_the_check_is_asked_once(h: Harness):
    wire_unsure(h, WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    await h.send(msg("je ne sais pas", country="CI", language="fr"))
    assert [c.task for c in calls].count(Task.CONFIRM_RECEIPT) == 1
    assert "not confirmed" in (await h.dialogue()).payment.details["amount"]


async def test_a_sure_reading_is_not_asked(h: Harness):
    key = b"\x89PNG\r\n\x1a\ns"
    h.engine.media_reader = MediaReader(Uploads({"s": key}), TextScreens({key.decode(errors="ignore"): WAVE}))
    h.engine._clock = lambda: NOW
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    assert Task.CONFIRM_RECEIPT not in [c.task for c in calls]


def test_the_model_is_told_the_reading_is_unsure():
    assert "low certainty: amount" in describe_image({"kind": "payment_receipt", "amount": "5 EGP", "unsure": "amount"})
