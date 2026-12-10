"""How long ago was the payment: calendar arithmetic in code, not in the model (test review п.5).

The model only extracts WHAT the user said ("yesterday evening", "on Saturday", "22/11", "24/11 at 10 am")
as a small structure; this module turns it into a range of hours in the user's time zone:

* a clock time -> an exact moment;
* a part of the day -> a range (morning 06-12, afternoon 12-18, evening 18-24, night 00-06);
* a day without a time -> the whole day (00:00-24:00), so "22/11" is not counted from midnight;
* a weekday -> the last such day before today, by the calendar ("on Saturday" on Tuesday 24.11 = 21.11).

If the range lies on both sides of 24 hours the engine asks for the hour. Without a time zone (no GEO)
a calendar answer cannot be turned into hours: the engine asks how many hours have passed.
"""
from __future__ import annotations

import datetime as dt
import re

PARTS = {"morning": (6, 12), "afternoon": (12, 18), "day": (10, 18), "evening": (18, 24), "night": (0, 6)}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# Single-zone countries of the persona pools (Consultant normally sends geo.timezone itself).
COUNTRY_TZ = {
    "EG": "Africa/Cairo", "KG": "Asia/Bishkek", "AR": "America/Argentina/Buenos_Aires", "CI": "Africa/Abidjan",
    "JO": "Asia/Amman", "TZ": "Africa/Dar_es_Salaam", "NG": "Africa/Lagos", "ET": "Africa/Addis_Ababa",
    "KE": "Africa/Nairobi", "ZM": "Africa/Lusaka", "LR": "Africa/Monrovia", "GH": "Africa/Accra",
    "ZA": "Africa/Johannesburg", "TR": "Europe/Istanbul", "AZ": "Asia/Baku", "SA": "Asia/Riyadh",
    "CG": "Africa/Brazzaville", "CD": "Africa/Kinshasa",
}


_ISO = re.compile(r"^\s*(?:(\d{4})-)?(\d{1,2})-(\d{1,2})")
_DM = re.compile(r"^\s*(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\s*$")


def _month_day(raw) -> tuple[int, int] | None:
    """(month, day) of "2026-11-25", "11-25", "25/11", "25.11.2025". The year is deliberately dropped."""
    text = str(raw or "")
    if m := _ISO.match(text):
        return int(m.group(2)), int(m.group(3))
    if m := _DM.match(text):
        return int(m.group(2)), int(m.group(1))
    return None


def _day(when: dict, today: dt.date) -> dt.date | None:
    raw = when.get("date")
    if raw:
        md = _month_day(raw)
        day = None
        if md is not None:
            # Retest 26.11 п.2: "25/11" came back from the model as 2025-11-25 (8776 h). A payment question is
            # about the last days, so the year is never taken from the model: the date is in the current year,
            # or in the previous one if it has not come yet ("22/11" said in January).
            for year in (today.year, today.year - 1):
                try:
                    day = dt.date(year, *md)
                except ValueError:  # 29/02 in a non-leap year, 31/04...
                    day = None
                    continue
                if day <= today:
                    break
        if day is not None:
            return day
    if when.get("days_ago") is not None:
        try:
            return today - dt.timedelta(days=int(float(when["days_ago"])))
        except (TypeError, ValueError):
            return None
    weekday = str(when.get("weekday") or "").strip().lower()
    if weekday in WEEKDAYS:
        back = (today.weekday() - WEEKDAYS.index(weekday)) % 7 or 7  # the last such day BEFORE today
        return today - dt.timedelta(days=back)
    return None


def _clock(raw) -> tuple[int, int] | None:
    m = re.match(r"^\s*(\d{1,2})(?:[:.](\d{2}))?(?::\d{2})?\s*$", str(raw or ""))
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    return (h, mi) if h < 24 and mi < 60 else None


def _with_part(clock: tuple[int, int] | None, part: str) -> tuple[int, int] | None:
    """Retest 8.12 п.5: "امبارح الساعة 5 العصر" came as time "5" + part "afternoon": that is 17:00, not 05:00."""
    if clock is None:
        return None
    h, mi = clock
    if part in ("afternoon", "evening") and h < 12:
        h += 12
    elif part == "day" and h <= 7:
        h += 12
    elif part == "night" and h == 12:
        h = 0
    return (h, mi) if h < 24 else clock


def hours_since(when: dict | None, now_local: dt.datetime) -> tuple[float, float] | None:
    """(min hours, max hours) since the moment described by ``when``; None if nothing usable."""
    if not when:
        return None
    today = now_local.date()
    day = _day(when, today)
    part = str(when.get("part_of_day") or "").strip().lower()
    clock = _with_part(_clock(when.get("time")), part)
    if day is None:
        if clock is None:
            return None
        day = today  # "at 10 am" -> today (or yesterday if that is still in the future)
        if dt.datetime.combine(day, dt.time(*clock), now_local.tzinfo) > now_local:
            day = today - dt.timedelta(days=1)
    tz = now_local.tzinfo
    if clock is not None:
        start = end = dt.datetime.combine(day, dt.time(*clock), tz)
    elif part in PARTS:
        lo, hi = PARTS[part]
        start = dt.datetime.combine(day, dt.time(lo), tz)
        end = dt.datetime.combine(day, dt.time(0), tz) + dt.timedelta(hours=hi)
    else:
        start = dt.datetime.combine(day, dt.time(0), tz)
        end = start + dt.timedelta(days=1)
    end = min(end, now_local)
    if start > now_local:
        return None
    to_h = lambda t: round((now_local - t).total_seconds() / 3600, 1)
    return to_h(end), to_h(start)


# ---------------------------------------------------------------- retest 29.11 п.1: a date the user typed
# "28.11" said on 29.11 came back from the model with a clock time it made up ("00:00") or as hours it counted
# itself from midnight (27 h), and the bot went straight to the L1 details. The user's own words decide: a date
# without any clock time is the whole day, so yesterday's date makes the engine ask the hour.

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_MONTHS = {
    # es / pt (retest 2.12 п.6: "2 de diciembre de 2026, 19:40 hs" on a Mercado Pago receipt)
    1: ("jan", "янв", "janv", "ene", "يناير", "كانون الثاني"), 2: ("feb", "фев", "févr", "fevr", "فبراير", "شباط"),
    3: ("mar", "мар", "mars", "مارس", "آذار"), 4: ("apr", "апр", "avr", "أبريل", "ابريل", "إبريل", "نيسان", "abr"),
    5: ("may", "мая", "май", "mai", "مايو", "أيار"), 6: ("jun", "июн", "juin", "يونيو", "حزيران"),
    7: ("jul", "июл", "juil", "يوليو", "تموز"), 8: ("aug", "авг", "août", "aout", "agosto", "أغسطس", "اغسطس", "آب"),
    9: ("sep", "сен", "sept", "سبتمبر", "أيلول"), 10: ("oct", "окт", "octobre", "أكتوبر", "اكتوبر", "تشرين الأول"),
    11: ("nov", "ноя", "novembre", "نوفمبر", "تشرين الثاني"), 12: ("dec", "дек", "déc", "dic", "dez", "ديسمبر", "كانون الأول"),
}
_TEXT_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_TEXT_DM = re.compile(r"(?<![\d:])(\d{1,2})\s?[./\-]\s?(\d{1,2})(?:\s?[./\-]\s?(\d{2,4}))?(?![\d:])")
_MONTH_WORD = "|".join(sorted((re.escape(w) for ws in _MONTHS.values() for w in ws), key=len, reverse=True))
_TEXT_DAY_MONTH = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th|-?го|er)?\s+(?:of\s+|de\s+)?({_MONTH_WORD})\w*",
                             re.I)
_TEXT_MONTH_DAY = re.compile(rf"\b({_MONTH_WORD})\w*\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)", re.I)
_CLOCK_WORDS = re.compile(r"midnight|noon|полноч|полдень|полудн|minuit|midi|منتصف الليل|الظهر|saa\s", re.I)


def _month_of(word: str) -> int | None:
    w = word.lower()
    for month, names in _MONTHS.items():
        if any(w.startswith(n.lower()) for n in names):
            return month
    return None


def date_in_text(text: str) -> tuple[str, str] | None:
    """("DD/MM", the text without that date) if the user typed a calendar date, else None."""
    t = (text or "").translate(_ARABIC_DIGITS)
    if m := _TEXT_ISO.search(t):
        day, month = int(m.group(3)), int(m.group(2))
    elif m := _TEXT_DM.search(t):
        day, month = int(m.group(1)), int(m.group(2))
    elif m := _TEXT_DAY_MONTH.search(t):
        day, month = int(m.group(1)), _month_of(m.group(2)) or 0
    elif m := _TEXT_MONTH_DAY.search(t):
        day, month = int(m.group(2)), _month_of(m.group(1)) or 0
    else:
        return None
    if not (1 <= day <= 31 and 1 <= month <= 12):
        return None
    return f"{day:02d}/{month:02d}", t[:m.start()] + " " + t[m.end():]


def date_without_clock(text: str) -> str | None:
    """"DD/MM" if the user typed a date and no clock time at all ("28.11", "on 27/11", "28 ноября")."""
    found = date_in_text(text)
    if found is None:
        return None
    date, rest = found
    if re.search(r"\d", rest) or _CLOCK_WORDS.search(rest):
        return None  # "28.11 at 10", "27/11 at midnight": the model's time stays
    return date


# ------------------------------------------------ correcting the bot's time zone guess (Kirill, 30.11)
# The zone comes from the country when the platform sends none. The user may live elsewhere: "у меня сейчас
# 10 утра" gives the offset itself, "я в другой стране" makes the country guess worthless.

_LOCAL_NOW = re.compile(
    r"(?:у (?:меня|нас) (?:сейчас|время)|по моему времени|по местному времени)\s*(?:уже\s*)?(\d{1,2})(?:[:.](\d{2}))?(?!\s*(?:дн|сут|недел))\s*(?:(?:часа|часов|час)\b\s*)?(утра|дня|вечера|ночи)?(?!\s*(?:час|дн|как|не |назад|жду|прошл|ждать))|"
    r"(?:сейчас у (?:меня|нас))\s*(?:уже\s*)?(\d{1,2})(?:[:.](\d{2}))?(?!\s*(?:дн|сут|недел))\s*(?:(?:часа|часов|час)\b\s*)?(утра|дня|вечера|ночи)?(?!\s*(?:час|дн|как|не |назад|жду|прошл|ждать))|"
    r"(?:my (?:local )?time is|local time is|here it'?s|it'?s now|time here is)\s*(?:now\s*)?(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?|"
    r"it'?s\s*(\d{1,2})(?::(\d{2}))?\s*([ap]\.?m\.?)?\s*(?:here|now here|for me|where i am)|"
    r"(?:الساعة عندي|عندي الساعة|الساعة دلوقتي عندي|الساعة الآن عندي)\s*(\d{1,2})(?:[:.](\d{2}))?\s*(الصبح|صباحا|صباحًا|مساء|مساءً|بالليل|العصر|الضهر|الظهر)?|"
    r"chez moi il est\s*(\d{1,2})\s*h\s*(\d{2})?\s*(du matin|du soir|de l'après-midi)?",
    re.I)
_PM = ("дня", "вечера", "pm", "p.m.", "p.m", "مساء", "مساءً", "بالليل", "العصر", "du soir", "de l'après-midi")
ZONE_DISPUTED = re.compile(
    r"другой стран|не в (?:этой )?стране|я не (?:в|из) |другой (?:часовой )?пояс|часовой пояс другой|"
    r"(?:i'?m|i am) (?:not in|in another|in a different)|(?:another|different) (?:country|time ?zone)|"
    r"مش في|في بلد تاني|بلد مختلف|توقيت مختلف|pas dans ce pays|autre pays|autre fuseau", re.I)


def local_time_in_text(text: str) -> tuple[int, int] | None:
    """(hour, minute) the user says it is NOW where they are ("у меня сейчас 10 утра", "it's 9 pm here")."""
    m = _LOCAL_NOW.search((text or "").translate(_ARABIC_DIGITS))
    if not m:
        return None
    groups = [g for g in m.groups()]
    for i in range(0, len(groups), 3):
        if groups[i] is not None:
            h, mi, mark = int(groups[i]), int(groups[i + 1] or 0), (groups[i + 2] or "").lower()
            break
    else:
        return None
    if mark in _PM and h < 12 and not (mark == "дня" and h >= 11):
        h += 12
    if mark in ("ночи", "am", "a.m.", "a.m") and h == 12:
        h = 0
    return (h, mi) if h < 24 and mi < 60 else None


def utc_offset_minutes(local: tuple[int, int], now_utc: dt.datetime) -> int:
    """The user's UTC offset from the clock time they said and our UTC now, rounded to 30 minutes."""
    utc = now_utc.astimezone(dt.timezone.utc)
    diff = (local[0] * 60 + local[1] - (utc.hour * 60 + utc.minute)) % 1440
    if diff > 14 * 60:
        diff -= 1440
    return int(round(diff / 30) * 30)


# ------------------------------------------------ retest 30.11 п.6/п.7: the date and time written on a receipt
_RECEIPT_CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp])?\.?\s*[Mm]?\.?(?![\d])")


def when_from_receipt(value: str | None) -> dict | None:
    """"30/11/2026 15:40", "8 September 2026, 9:27 PM" -> {"date": "30/11", "time": "15:40"} (the payment_when of
    the analysis), or None. Only what is written on the receipt: the phone clock never gets here (ocr.py)."""
    if not value:
        return None
    found = date_in_text(value)
    if found is None:
        return None
    date, rest = found
    when: dict = {"date": date}
    if m := _RECEIPT_CLOCK.search(rest):
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if ap == "p" and h < 12:
            h += 12
        elif ap == "a" and h == 12:
            h = 0
        if h < 24 and mi < 60:
            when["time"] = f"{h:02d}:{mi:02d}"
    return when


# ------------------------------------------------ retest 8.12 п.5: the time of the payment in the L1 card
# "вчера в 5 вечера" (07.12 17:00) became "06.12.2026 23:00" in the card: the card subtracted the waiting time (the
# edge of a range) from now. The card takes the moment from the player's words / the parsed answer instead.

_TODAY = re.compile(r"\btoday\b|сегодня|اليوم|النهارد[ةه]|النهاردة|aujourd'?hui|\bleo\b|\bhoy\b", re.I)
_BEFORE_YESTERDAY = re.compile(r"day before yesterday|позавчера|(?:ا|أ)ول (?:ا|إ)مبارح|(?:ا|أ)ول (?:ا|أ)مس|"
                               r"avant-?hier|\bjuzi\b|anteayer", re.I)
_YESTERDAY = re.compile(r"yesterday|вчера|(?:ا|إ)مبارح|(?:ا|أ)مس\b|البارح[ةه]|\bhier\b|\bjana\b|\bayer\b", re.I)
_WORD_CLOCK = re.compile(
    r"(?<![\d:./])(\d{1,2})(?:\s?[:.h]\s?(\d{2}))?\s*(?:o'?clock|час(?:а|ов)?|h\b)?\s*"
    r"(a\.?m\.?|p\.?m\.?|утра|дня|вечера|ночи|الصبح|صباحا|صباحًا|الظهر|الضهر|العصر|المغرب|مساء|مساءً|المسا|بالليل|"
    r"الليل|du matin|de l'?apr[eè]s-midi|du soir|de la nuit)?(?![\d./])", re.I)
_PM_WORDS = re.compile(r"p\.?m|дня|вечера|العصر|المغرب|مساء|المسا|بالليل|الليل|apr[eè]s-midi|soir",
                       re.I)
_AT_WORDS = re.compile(r"\bat\b|\bв\b|الساعة|الساعه|الساع[ةه]|\bà\b|\bvers\b|\bsaa\b|\ba las\b", re.I)


def moment_in_text(text: str, now_local: dt.datetime) -> dt.datetime | None:
    """The moment of the payment from the player's own words ("yesterday at 5 pm", "вчера в 5 вечера",
    "امبارح الساعة 5 العصر", "28.11 at 10:30") in the zone of ``now_local``; None if there is no day AND hour."""
    t = (text or "").translate(_ARABIC_DIGITS)
    if re.search(r"\bsaa\b", t, re.I):
        return None  # Swahili time is counted from 6 am ("saa 5 jioni" = 23:00): left to the waiting time
    today = now_local.date()
    found = date_in_text(t)
    if found is not None:
        date, rest = found
        day = _day({"date": date}, today)
    else:
        rest = t
        day = (today - dt.timedelta(days=2) if _BEFORE_YESTERDAY.search(t) else
               today - dt.timedelta(days=1) if _YESTERDAY.search(t) else today if _TODAY.search(t) else None)
    if day is None:
        return None
    for m in _WORD_CLOCK.finditer(rest):
        h, mi, mark = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "")
        if not (m.group(2) or mark or _AT_WORDS.search(rest[max(0, m.start() - 12):m.start()])):
            continue  # "3 days", "2 часа": a number without a clock sign
        if re.match(r"\s*(?:days?|дн|сут|час(?:а|ов)?\s+назад|hours?|ساع[اةه]ت?\s+|يوم|jours?|siku|saa\s+\d)",
                    t[m.end():] if found is None else rest[m.end():], re.I) and not mark and not m.group(2):
            continue
        if mark and _PM_WORDS.search(mark) and h < 12 and not (mark.lower() == "дня" and h >= 11):
            h += 12
        elif mark and re.match(r"a\.?m|ночи|de la nuit", mark, re.I) and h == 12:
            h = 0
        if h < 24 and mi < 60:
            return dt.datetime.combine(day, dt.time(h, mi), now_local.tzinfo)
    return None


def moment(when: dict | None, now_local: dt.datetime) -> dt.datetime | None:
    """The exact moment of a parsed answer (``payment_when``) if it has a day and a clock time, else None."""
    if not when:
        return None
    day = _day(when, now_local.date())
    clock = _with_part(_clock(when.get("time")), str(when.get("part_of_day") or "").strip().lower())
    if clock is None:
        return None
    if day is None:
        day = now_local.date()
        if dt.datetime.combine(day, dt.time(*clock), now_local.tzinfo) > now_local:
            day -= dt.timedelta(days=1)
    return dt.datetime.combine(day, dt.time(*clock), now_local.tzinfo)
