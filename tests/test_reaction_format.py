"""28.12, live widget: Consultant answered 400 to every BotReplyMessage, because the required "tag" was not sent."""
from __future__ import annotations

import pytest

from support_bot.consultant.client import ConsultantError
from support_bot.consultant.models import BotReplyMessage

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

# «Обязательность» in the tables of the integration document
REQUIRED = {
    "BotMessage": {"chatId", "text"},
    "BotReplyMessage": {"chatId", "replyMessageId", "text", "result", "tag"},
    "SupportBotMessage": {"chatId", "text"},
    "InvokeOperator": {"chatId"},
    "ResolveChat": {"chatId", "timeSeconds"},
    "ChangeChatLanguage": {"chatId", "languageCode"},
    "PongActivity": set(),
}


class Strict:
    """Consultant with the validation of the document; ``refuse``: what else it does not take."""

    def __init__(self, inner, refuse=lambda p: False):
        self.inner, self.refuse, self.errors = inner, refuse, []

    async def send(self, reaction):
        p = reaction.to_payload()
        missing = REQUIRED[p["$type"]] - p.keys()
        markup = p.get("replyMarkup")
        if markup is not None:
            missing |= {"buttons", "rows"} - markup.keys()
        if missing or self.refuse(p):
            self.errors.append((p["$type"], missing))
            raise ConsultantError(400, f"missing required properties: {sorted(missing)}")
        await self.inner.send(reaction)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _strict(**kw):
    h = Harness()
    h.dispatcher.client = Strict(h.consultant, **kw)
    return h


async def test_every_reaction_of_a_payment_case_has_the_required_fields():
    h = _strict()
    await h.send(set_chat(), msg("Deposit", variant="cat:deposit"), msg("my deposit did not arrive"), msg("????"),
                 msg("3 days already"), msg("Vodafone Cash, 01012345678"), msg("1000, yesterday at 8:40"),
                 msg("I want an operator"))
    assert h.dispatcher.client.errors == []
    assert "BotReplyMessage" in h.consultant.types()


def test_result_and_tag_are_always_sent():
    p = BotReplyMessage(chat_id="c", reply_message_id=1, text="t").to_payload()
    assert p["tag"] == [] and p["result"] == "Partial"


@pytest.mark.parametrize("refuse, buttons", [
    (lambda p: p["$type"] == "BotReplyMessage", True),
    (lambda p: p["$type"] == "BotReplyMessage" or "replyMarkup" in p, False),
])
async def test_rejected_answer_is_sent_in_a_plainer_form(refuse, buttons):
    h = _strict(refuse=refuse)
    await h.send(msg("my deposit did not arrive"))
    last = h.consultant.sent[-1]
    assert last["$type"] == "BotMessage" and last["text"] and ("replyMarkup" in last) is buttons
    await h.send(msg("3 days already"))
    assert len(h.consultant.sent) == 2 and "InvokeOperator" not in h.consultant.types()


async def test_operator_is_called_when_nothing_is_accepted():
    h = _strict(refuse=lambda p: p["$type"] in ("BotReplyMessage", "BotMessage"))
    await h.send(msg("my deposit did not arrive"))
    assert h.consultant.types() == ["InvokeOperator"]
    assert (await h.dialogue()).handed_off


async def test_network_error_is_not_sent_twice_in_another_form():
    h = _strict()
    calls = []

    async def send(reaction):
        calls.append(type(reaction).__name__)
        raise ConsultantError(0, "timeout")

    h.dispatcher.client.send = send
    await h.send(msg("my deposit did not arrive"))
    assert calls == ["BotReplyMessage"]
