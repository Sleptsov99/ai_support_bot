"""16.12: an amount / date the server read with low certainty (only an extra OCR pass saw it, or several SMS on one
screen). Retest 18.12 п.1: it is no longer shown to the player with Yes / No, only marked in the card."""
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


async def test_an_unsure_amount_is_not_shown_to_the_player_any_more(h: Harness):
    """Retest 18.12 п.1 replaced the check of 16.12: «¿Está bien así?» without saying what was read confused the
    player. An unsure value is never shown to confirm; it goes to the card marked «read with low certainty» and the
    player is asked for the amount as if it was not read (tests/test_retest_1812.py)."""
    wire_unsure(h, WAVE)
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    assert Task.CONFIRM_RECEIPT not in [c.task for c in calls]
    assert buttons(h) == ["wait:lt2", "wait:2to24", "wait:gt24"]
    p = (await h.dialogue()).payment
    assert "amount" not in p.details and p.details["paid_at"].startswith("8 sept. 2026")  # the sure date stays
    assert (await h.dialogue()).awaiting == "wait_time"


async def test_a_sure_reading_is_not_asked(h: Harness):
    key = b"\x89PNG\r\n\x1a\ns"
    h.engine.media_reader = MediaReader(Uploads({"s": key}), TextScreens({key.decode(errors="ignore"): WAVE}))
    h.engine._clock = lambda: NOW
    calls = record(h)
    await h.send(set_chat(), msg("mon dépôt n'est pas arrivé", media=photo(), country="CI", language="fr"))
    assert Task.CONFIRM_RECEIPT not in [c.task for c in calls]


def test_the_model_is_told_the_reading_is_unsure():
    assert "low certainty: amount" in describe_image({"kind": "payment_receipt", "amount": "5 EGP", "unsure": "amount"})
