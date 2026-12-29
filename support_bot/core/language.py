"""Language rules (ТЗ п.8).

* 12 supported languages; the bot also understands others if the model does.
* Reply language = language of the LAST user message.
* If the language cannot be determined -> English.
"""
from __future__ import annotations

import re

SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "en": "English",
    "ky": "Kyrgyz",
    "es": "Spanish",
    "fr": "French",
    "ru": "Russian",
    "sw": "Swahili",
    "am": "Amharic",
    "af": "Afrikaans",
    "zu": "Zulu",
    "tr": "Turkish",
    "az": "Azerbaijani",
}
DEFAULT_LANGUAGE = "en"


def normalize(code: str | None) -> str | None:
    """'en-US' / 'EN_us' / 'en' -> 'en'. Returns None for empty input."""
    if not code:
        return None
    return code.replace("_", "-").split("-")[0].strip().lower() or None


def choose_language(detected: str | None, platform_code: str | None) -> str:
    """Pick the reply language.

    detected      - language of the last message as detected by the LLM / detector
    platform_code - languageCode from the Consultant event (client UI language)

    Text wins over platform settings (the user may write in another language
    than the UI). Any language the model can handle is allowed, not only the
    12 supported ones; if nothing is known we fall back to English.
    """
    return normalize(detected) or normalize(platform_code) or DEFAULT_LANGUAGE


# ------------------------------------------------------------------ the alphabet of a message (live chat 28.12)
# The first language of a script is taken when nothing else is known.
SCRIPTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "arabic": ("\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff",
               ("ar", "fa", "ur", "ckb", "ku", "ps", "sd", "ug")),
    "cyrillic": ("\u0400-\u052f", ("ru", "ky", "kk", "uk", "be", "bg", "sr", "mk", "mn", "tg", "uz", "tt")),
    "ethiopic": ("\u1200-\u139f\u2d80-\u2ddf", ("am", "ti")),
}
_SCRIPT_RE = {name: re.compile(f"[{chars}]") for name, (chars, _) in SCRIPTS.items()}
_LETTER = re.compile(r"[^\W\d_]")
# Words that say nothing about the language: addresses, tokens with digits (amounts, IDs), names of payment methods
# and currencies, "ok"
_ADDRESS = re.compile(r"https?://\S+|\S+@\S+|\[[^\]]*\]|\S*\d\S*")
_NEUTRAL = re.compile(
    r"\b(?:ok(?:ay|ey)?|sir|id|sms|pin|otp|app|avabet|ava\.?bet|vodafone|etisalat|orange|zain|airtel(?:tigo)?|mtn|momo|wave|"
    r"opay|palm ?pay|insta ?pay|m-?pesa|vodacom|halo ?pesa|tigo ?pesa|yas|telebirr|cbe|birr|cliq|e?manat|mbank|o!?dengi|"
    r"stc|zamtel|ozow|papara|havale|eft|visa|mastercard|mercado|pago|naranja|brubank|lemon|prex|ual[aá]|crypto|usdt|"
    r"bitcoin|btc|cash|money|pay|bank|egp|usd|eur|ngn|kes|tzs|kgs|xof|xaf|zar|ars|azn|try|jod|sar|aed|etb|ghs|ugx|zmw|"
    r"google|android|iphone|whatsapp|telegram|facebook|instagram)\b", re.I)


def _own_words(text: str) -> str:
    return _NEUTRAL.sub(" ", _ADDRESS.sub(" ", text or ""))


def script_of(texts: list[str]) -> str | None:
    """The script of the player's last message that says anything: a name from SCRIPTS, "other" (Latin and the rest,
    the model decides), or None when there are only digits, brands and "ok"."""
    for text in reversed(texts):
        words = _own_words(text)
        letters = len(_LETTER.findall(words))
        if not letters:
            continue
        for name, rx in _SCRIPT_RE.items():
            if (n := len(rx.findall(words))) >= 2 and n * 2 > letters:
                return name
        return "other"
    return None


def fits_script(language: str | None, script: str | None) -> bool:
    return script in SCRIPTS and normalize(language) in SCRIPTS[script][1]


def language_by_script(script: str | None, *known: str | None) -> str | None:
    """A text in Arabic letters is never English: the first of the known languages written in this script, else the
    main one. None for Latin letters and for neutral messages."""
    if script not in SCRIPTS:
        return None
    return next((normalize(x) for x in known if fits_script(x, script)), SCRIPTS[script][1][0])
