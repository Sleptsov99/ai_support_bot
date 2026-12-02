"""Retest 29.11 («Ретест 29.11: что осталось исправить»): one test per item of the document."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

from support_bot.core.engine import BROKEN_CHAR
from support_bot.core.llm import Composed, Task
from support_bot.core.timeparse import date_without_clock

from .conftest import Harness
from .fakes import client_message as msg
from .fakes import set_chat
from .test_retest import at, labels, patch_analysis, with_buttons

BISHKEK = ZoneInfo("Asia/Bishkek")
CAIRO = ZoneInfo("Africa/Cairo")
KG_NOW = dt.datetime(2026, 11, 29, 3, 0, tzinfo=BISHKEK)  # the player's 29.11, 03:00
EG_NOW = dt.datetime(2026, 11, 28, 23, 0, tzinfo=CAIRO)  # the player's 28.11, 23:00


def kg(text: str, **kw) -> dict:
    ev = msg(text, country="KG", language="ru", **kw)
    ev["geo"]["timezone"] = "Asia/Bishkek"
    return ev


# ------------------------------------------------- п.1 (P0) yesterday's date without the hour

def test_a_typed_date_without_a_clock_time_is_found_in_any_form():
    for text, date in (("28.11", "28/11"), ("27/11", "27/11"), ("on 28 November", "28/11"), ("28 ноября", "28/11"),
                       ("٢٧/١١", "27/11"), ("2026-11-28", "28/11"), ("депозит 28.11 вечером", "28/11")):
        assert date_without_clock(text) == date, text
    for text in ("28.11 в 10", "28.11 at 10:30", "27/11 at midnight", "3 hours", "500", "ok"):
        assert date_without_clock(text) is None, text


async def test_kyrgyzstan_yesterdays_date_with_a_made_up_midnight_asks_the_hour(h: Harness):
    at(h, KG_NOW)  # the model filled the hour itself: 28.11 00:00 -> 27 h -> L1 details on the retest
    patch_analysis(h, fn=lambda req, a: {"payment_when": {"date": "2026-11-28", "time": "00:00"}}
                   if "28.11" in req.text else {})
    await h.send(set_chat(), kg("депозит не пришел"), kg("28.11"))
    assert h.llm.compose_calls[-1].task is Task.CLARIFY_WAIT_TIME
    d = await h.dialogue()
    assert not d.payment.over_threshold


async def test_egypt_yesterdays_date_counted_by_the_model_asks_the_hour(h: Harness):
    at(h, EG_NOW)  # the model counted 47 h from midnight of 27.11 itself
    patch_analysis(h, fn=lambda req, a: {"wait_hours": 47.0, "payment_when": None} if "27/11" in req.text else {})
    await h.send(set_chat(), msg("deposit not arrived"), msg("27/11"))
    assert h.llm.compose_calls[-1].task is Task.CLARIFY_WAIT_TIME
    d = await h.dialogue()
    assert not d.payment.over_threshold


async def test_a_date_before_yesterday_is_counted_from_midnight_at_once(h: Harness):
    at(h, KG_NOW)
    await h.send(set_chat(), kg("депозит не пришел"), kg("27.11"))
    assert h.llm.compose_calls[-1].task is Task.COLLECT_PAYMENT_DETAILS
    assert (await h.dialogue()).payment.over_threshold


async def test_yesterdays_date_with_the_hour_keeps_the_hour(h: Harness):
    at(h, KG_NOW)  # "28.11 в 22" -> 5 h -> within the norm, no question about the hour
    patch_analysis(h, fn=lambda req, a: {"payment_when": {"date": "2026-11-28", "time": "22:00"}}
                   if "28.11" in req.text else {})
    await h.send(set_chat(), kg("депозит не пришел"), kg("28.11 в 22"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM
    assert (await h.dialogue()).payment.wait_hours == 5.0


# -------------------------------------------------- п.2 (P2) "which methods?" for Kyrgyzstan

async def test_kyrgyzstan_methods_question_names_the_methods_as_buttons(h: Harness):
    await h.send(set_chat(), kg("какими способами можно пополнить счет?"))
    last = h.llm.compose_calls[-1]
    assert last.task is Task.ANSWER
    assert labels(h.consultant.for_chat("chat1")[-1])[:4] == ["MBank", "O!Dengi", "Bank card", "Crypto"]
    assert any("name the deposit methods" in f for f in last.facts)
    assert any("MBank, O!Dengi, Bank card, Crypto" in f for f in last.facts)


async def test_methods_question_seen_only_by_the_model_gets_the_buttons_too(h: Harness):
    patch_analysis(h, asks_methods=True, category="deposit")  # words the code does not know
    await h.send(set_chat(), msg("Kenya pay options for AvaBet account please", country="KE"))
    assert labels(h.consultant.for_chat("chat1")[-1])[:3] == ["M-Pesa", "Airtel Money", "Crypto"]


async def test_tapping_a_method_after_the_question_continues_the_deposit_topic(h: Harness):
    await h.send(set_chat(), kg("как пополнить счет?"), kg("MBank", variant="method:0"))
    d = await h.dialogue()
    assert d.current == "deposit" and d.payment is None
    assert "InvokeOperator" not in h.consultant.types()


async def test_missing_deposit_is_not_taken_for_a_methods_question(h: Harness):
    await h.send(set_chat(), kg("пополнил счет через MBank, деньги не пришли"))
    assert h.llm.compose_calls[-1].task is Task.ASK_WAIT_TIME


# ------------------------------------------------------ п.3 (P2) broken characters in a button

async def test_egypt_how_to_deposit_buttons_are_the_table_names(h: Harness):
    with_buttons(h, "فودافون كاش", "أوري��ج كاش")  # what the model offered on the retest
    await h.send(set_chat(), msg("ازاي اشحن الحساب؟", language="ar"))
    got = labels(h.consultant.for_chat("chat1")[-1])
    assert got[:5] == ["Vodafone Cash", "Etisalat Cash", "Orange Cash", "InstaPay", "Crypto"]
    assert not any(BROKEN_CHAR in x for x in got)


async def test_a_model_button_with_broken_characters_is_dropped(h: Harness):
    with_buttons(h, "أوري��ج كاش", "I'll wait")
    await h.send(set_chat(), msg("my bonus problem"))
    assert labels(h.consultant.for_chat("chat1")[-1]) == ["I'll wait"]


async def test_broken_characters_in_the_text_are_rewritten(h: Harness):
    real, drafts = h.llm.compose, iter(["اشحن عن طريق أوري��ج كاش من الكاشير.", None])

    async def compose(req):
        c = await real(req)
        draft = next(drafts, None)
        return Composed(draft, c.result, c.options) if draft else c
    h.llm.compose = compose  # type: ignore[method-assign]
    await h.send(set_chat(), msg("my bonus problem"))
    assert h.llm.compose_calls[-1].fix_hint and "broken characters" in h.llm.compose_calls[-1].fix_hint
    assert BROKEN_CHAR not in h.consultant.last_text("chat1")



# ------------------------------------- no GEO, but the user still names a clock time (Kirill, 30.11)

UTC_NOW = dt.datetime(2026, 11, 30, 10, 0, tzinfo=dt.timezone.utc)  # Buenos Aires 07:00 .. Bishkek 16:00


def nogeo(text: str, **kw) -> dict:
    return msg(text, country=None, **kw)


def when_for(mapping: dict[str, dict]):
    return lambda req, a: {"payment_when": mapping[req.text], "wait_hours": None, "wait_hours_max": None} \
        if req.text in mapping else {}


async def test_no_geo_today_at_9_is_within_the_norm_in_every_zone(h: Harness):
    at(h, UTC_NOW)
    patch_analysis(h, fn=when_for({"today at 9am": {"days_ago": 0, "time": "09:00"}}))
    await h.send(set_chat(), nogeo("deposit not arrived"), nogeo("today at 9am"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM
    assert (await h.dialogue()).payment.within_norm


async def test_no_geo_a_date_and_hour_three_days_ago_goes_to_the_details_at_once(h: Harness):
    at(h, UTC_NOW)
    patch_analysis(h, fn=when_for({"27.11 в 22": {"date": "2026-11-27", "time": "22:00"}}))
    await h.send(set_chat(), nogeo("депозит не пришел", language="ru"), nogeo("27.11 в 22", language="ru"))
    assert h.llm.compose_calls[-1].task is Task.COLLECT_PAYMENT_DETAILS
    assert (await h.dialogue()).payment.over_threshold


async def test_no_geo_yesterday_at_15_asks_the_hours_once_not_the_clock_time(h: Harness):
    at(h, UTC_NOW)  # 16 h in Buenos Aires, 25 h in Bishkek: both sides of 24 h
    patch_analysis(h, fn=when_for({"вчера в 15:00": {"days_ago": 1, "time": "15:00"}}))
    await h.send(set_chat(), nogeo("депозит не пришел", language="ru"), nogeo("вчера в 15:00", language="ru"))
    last = h.llm.compose_calls[-1]
    assert last.task is Task.CLARIFY_WAIT_TIME
    assert any("how many hours" in f and "Do NOT ask for the date or the clock time" in f for f in last.facts)
    await h.send(nogeo("вчера в 15:00", language="ru"))  # the same answer again: no third question, for the client
    assert h.llm.compose_calls[-1].task is Task.COLLECT_PAYMENT_DETAILS


async def test_no_geo_yesterday_at_15_then_hours_are_counted(h: Harness):
    at(h, UTC_NOW)
    patch_analysis(h, fn=when_for({"вчера в 15:00": {"days_ago": 1, "time": "15:00"}}))
    await h.send(set_chat(), nogeo("депозит не пришел", language="ru"), nogeo("вчера в 15:00", language="ru"),
                 nogeo("часов 18", language="ru", variant="wait:2to24"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM


async def test_hours_answering_how_many_hours_is_not_a_correction(h: Harness):
    at(h, UTC_NOW)
    patch_analysis(h, fn=when_for({"вчера в 15:00": {"days_ago": 1, "time": "15:00"}}))
    await h.send(set_chat(), nogeo("депозит не пришел", language="ru"), nogeo("вчера в 15:00", language="ru"),
                 nogeo("прошло часов 18", language="ru"))
    last = h.llm.compose_calls[-1]
    assert last.task is Task.PAYMENT_WITHIN_NORM and not any("corrected" in f for f in last.facts)


# --------------------------- the user corrects the bot's guess of the zone / the hours (Kirill, 30.11)

KG_UTC = dt.datetime(2026, 11, 29, 5, 0, tzinfo=dt.timezone.utc)  # Bishkek 11:00, Buenos Aires 02:00


def kg_guess(text: str, **kw) -> dict:
    """Kyrgyzstan without geo.timezone: the bot takes Bishkek from the country (an indirect guess)."""
    ev = msg(text, country="KG", language="ru", **kw)
    ev["geo"].pop("timezone")
    return ev


def corrected(h: Harness) -> bool:
    return any("the user corrected the time" in f for f in h.llm.compose_calls[-1].facts)


async def _over_24_by_the_guess(h: Harness) -> None:
    at(h, KG_UTC)  # "28.11 в 9:00" by Bishkek = 26 h -> details for L1
    patch_analysis(h, fn=when_for({"28.11 в 9:00": {"date": "2026-11-28", "time": "09:00"}}))
    await h.send(set_chat(), kg_guess("депозит не пришел"), kg_guess("28.11 в 9:00"))
    assert h.llm.compose_calls[-1].task is Task.COLLECT_PAYMENT_DETAILS


async def test_user_local_clock_time_corrects_the_zone_guess(h: Harness):
    await _over_24_by_the_guess(h)
    await h.send(kg_guess("нет, у меня сейчас 2 ночи"))  # UTC-3: 28.11 09:00 was 17 h ago
    d = await h.dialogue()
    assert d.utc_offset_minutes == -180
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM and corrected(h)
    assert d.payment.wait_hours == 17.0 and not d.payment.over_threshold


async def test_model_local_time_field_is_used_too(h: Harness):
    await _over_24_by_the_guess(h)
    patch_analysis(h, fn=lambda req, a: {"user_local_time": "02:00", "payment_when": None}
                   if "ночь" in req.text else {})
    await h.send(kg_guess("тут глубокая ночь, два часа"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM and corrected(h)


async def test_user_hours_win_over_the_calculation_both_ways(h: Harness):
    await _over_24_by_the_guess(h)
    await h.send(kg_guess("да нет, прошло всего 3 часа"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM and corrected(h)
    assert (await h.dialogue()).payment.wait_hours == 3.0
    await h.send(kg_guess("хотя нет, прошло уже 30 часов"))
    assert h.llm.compose_calls[-1].task is Task.COLLECT_PAYMENT_DETAILS and corrected(h)
    assert "InvokeOperator" not in h.consultant.types()


async def test_another_country_drops_the_guess_and_asks_the_hours_once(h: Harness):
    await _over_24_by_the_guess(h)
    await h.send(kg_guess("я в другой стране"))  # 17 h in Buenos Aires .. 26 h in Bishkek
    d = await h.dialogue()
    last = h.llm.compose_calls[-1]
    assert d.zone_guess_rejected and not d.payment.over_threshold
    assert last.task is Task.CLARIFY_WAIT_TIME and corrected(h)
    assert any("Do NOT ask for the date or the clock time" in f for f in last.facts)
    await h.send(kg_guess("часов 18", variant="wait:2to24"))
    assert h.llm.compose_calls[-1].task is Task.PAYMENT_WITHIN_NORM


def test_local_clock_phrases_are_not_taken_for_durations():
    from support_bot.core.timeparse import local_time_in_text
    assert local_time_in_text("у меня сейчас 10 утра") == (10, 0)
    assert local_time_in_text("сейчас у меня 3 часа дня") == (15, 0)
    assert local_time_in_text("it's 9 pm here") == (21, 0)
    assert local_time_in_text("الساعة عندي ١٠ الصبح") == (10, 0)
    for text in ("у меня сейчас 3 дня как жду", "у меня сейчас 3 часа как жду", "прошло 3 часа", "у меня 3 дня"):
        assert local_time_in_text(text) is None, text
