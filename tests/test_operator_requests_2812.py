"""Live chat 28.12 (b3785): the player asked for an operator 7 times. ТЗ 14.3: five tries, the 6th request is L1.

The first request came without a topic; on the second one the model called the same problem "deposit" and the
counter started again.
"""
from __future__ import annotations

import pytest

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat

LIVE = ["operator please", "operator!", "OPERATOR", "bro, call the operator wtf",
        "operator operator operator operator operator operator", "OPERATOR"]


def _model(h: Harness, script: dict[int, dict]) -> None:
    """What the model says about the n-th operator request (from 1) on top of the keyword NLU."""
    import dataclasses

    orig, n = h.llm.analyze, {"n": 0}

    async def analyze(req):
        a = await orig(req)
        if a.wants_operator:
            n["n"] += 1
            a = dataclasses.replace(a, **script.get(n["n"], {}))
        return a

    h.llm.analyze = analyze


async def _escalated_at(h: Harness, texts) -> int | None:
    for i, text in enumerate(texts, 1):
        await h.send(msg(text))
        if "InvokeOperator" in h.consultant.types():
            return i
    return None


DEPOSIT = {"category": "deposit", "signal": "repeat"}


@pytest.mark.parametrize("name, script", [
    ("live chat", {1: {"signal": "progress"}, **{i: DEPOSIT for i in range(2, 9)}}),
    ("topic later", {i: DEPOSIT for i in range(4, 9)}),
    ("topic jumps", {2: DEPOSIT, 3: {"category": "withdrawal", "signal": "repeat"},
                     4: {"category": "account", "signal": "new_request"},
                     5: {"category": "deposit", "signal": "dissatisfied"}}),
    ("group D guess", {i: {"category": "rules", "signal": "new_request"} for i in range(2, 9)}),
    ("payment flow", {i: {**DEPOSIT, "payment_issue": "deposit"} for i in range(4, 9)}),
])
async def test_the_sixth_operator_request_is_handed_over(h: Harness, name, script):
    _model(h, script)
    await h.send(set_chat(), msg("hey"))
    assert await _escalated_at(h, LIVE) == 6


async def test_a_new_problem_named_by_the_player_still_starts_its_own_cycle(h: Harness):
    await h.send(set_chat(), msg("bonus problem"))
    for _ in range(4):
        await h.send(msg("operator please"))
    _model(h, {1: {"category": "registration", "signal": "new_request"}})
    await h.send(msg("registration problem, operator"))
    d = await h.dialogue()
    assert d.current == "registration" and d.issue.failures == 1 and d.issues["bonuses"].failures == 4


async def test_failures_without_a_topic_wait_for_a_problem_that_can_be_escalated(h: Harness):
    await h.send(set_chat(), msg("operator please"), msg("operator please"), msg("I want to become a partner"))
    assert (await h.dialogue()).issue.failures == 0
    await h.send(msg("bonus problem"))
    d = await h.dialogue()
    assert d.current == "bonuses" and d.issue.failures == 2
