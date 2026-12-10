"""Rule-based redaction of personal data with a local vault (the originals never leave this process)."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from collections import OrderedDict
from dataclasses import dataclass, field

# Our own contacts are not personal data and the model must be able to give them.
PUBLIC_EMAIL_DOMAINS = ("ava.bet",)

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
# A run of digits with spaces / dashes / dots inside, optionally with a leading "+": cards, phones, wallets, IDs.
_DIGITS = re.compile(r"(?<![\w+])\+?\d(?:[ \-.]?\d){6,22}(?!\w)")
# Secrets after a keyword: CVV / PIN / password / SMS code, in the supported languages.
_SECRET = re.compile(
    r"(?<!promo )(?<!промо)(?<!бонус )"
    r"(cvv2?|cvc2?|pin(?:[- ]?code)?|пин(?:[- ]?код)?|пароль|password|passcode|otp|one[- ]time code|sms[- ]?code|"
    r"смс[- ]?код|код из смс|код подтверждения|verification code|code|код|كلمة (?:المرور|السر)|رمز(?: التحقق)?|"
    r"mot de passe|code secret|contraseña|clave|şifre|parol|nenosiri|nambari ya siri|ምስጢር ቁጥር)"
    r"(\s*(?:is|это|:|=|-|—)?\s*)([^\s,;]{3,64})",
    re.I,
)


# Names and addresses have no format: only what follows "my name is" / "address:" in the 12 languages of the ТЗ
# (and Franco-Arabic). A word right after such a phrase is masked even if it is also a common word.
_W = r"[^\W\d_][\w'’\-]*\.?"
_NAME_LEAD = (
    r"my (?:full |real )?name is|my name'?s|full name\s*[:\-]|first name\s*[:\-]|last name\s*[:\-]|"
    r"\bname\s*[:\-]|card ?holder(?: name)?\s*[:\-]?|"
    r"меня зовут|зовут меня|мо[её] (?:полное )?имя(?: -| —|:)?|\bфио\s*[:\-]?|\bимя\s*[:\-]|фамилия\s*[:\-]?|"
    r"владел(?:ец|ица) карты\s*[:\-]?|"
    r"je m['’]appelle|mon nom (?:complet )?(?:est|:)|nom complet\s*[:\-]?|nom et pr[ée]nom\s*[:\-]?|"
    r"me llamo|mi nombre (?:completo )?es|nombre completo\s*[:\-]?|"
    r"benim ad[ıi]m|ad[ıi] soyad[ıi]?\s*[:\-]?|ad soyad\s*[:\-]?|\bismim\b|"
    r"m[əe]nim ad[ıi]m|ad[ıi]m v[əe] soyad[ıi]m|"
    r"jina langu ni|jina langu|\bnaitwa|jina kamili\s*[:\-]?|"
    r"менин атым|аты-ж[өо]н[үу]\s*[:\-]?|"
    r"my naam is|ek is genoem|"
    r"igama lami ngu-?|igama lami|"
    r"(?:ana )?esm[iy]|\bismi\b|"
    r"(?:انا |أنا )?اسم[يى](?: هو)?(?: بالكامل| الكامل)?|الاسم(?: الكامل| بالكامل)?\s*[:\-]|"
    r"ስሜ|ሙሉ ስሜ"
)
_NAME_CTX = re.compile(rf"(?P<lead>(?:{_NAME_LEAD})\s*[:\-–]?\s*)(?P<val>{_W}(?:\s+{_W}){{0,3}})", re.I)
_ADDR_LEAD = (
    r"my (?:home )?address is|\baddress\s*[:\-]|i live at|"
    r"мой адрес(?: -| —|:)?|\bадрес\s*[:\-]|(?:живу|проживаю) по адресу|"
    r"mon adresse(?: est| :|:)?|\badresse\s*[:\-]|j['’]habite au|"
    r"mi direcci[óo]n(?: es)?|direcci[óo]n\s*[:\-]|"
    r"adresim|\badres\s*[:\-]|ünvan[ıi]m|ünvan\s*[:\-]|"
    r"anwani yangu(?: ni)?|anwani\s*[:\-]|"
    r"дарегим|дарек\s*[:\-]|"
    r"my adres(?: is)?|ikheli lami|"
    r"عنوان[يى](?: هو)?|العنوان\s*[:\-]|"
    r"አድራሻዬ"
)
_ADDR_CTX = re.compile(rf"(?P<lead>(?:{_ADDR_LEAD})\s*[:\-–]?\s*)(?P<val>[^\s!?؟;.](?:[^\n!?؟;.]|\.(?=\S)|(?<=\b\w)\.|(?<=\b\w\w)\.|(?<=\b\w\w\w)\.){{2,100}})", re.I)
_NAME_STOP = {
    "and", "but", "i", "i'm", "my", "please", "from", "account", "id", "phone",
    "и", "а", "но", "пожалуйста", "мой", "моя", "номер", "из", "аккаунт",
    "et", "mais", "mon", "ma", "de", "y", "pero", "mi", "ve", "ama", "benim", "hesap", "və", "amma", "mənim",
    "na", "lakini", "kutoka", "naomba", "ни", "менин", "жана", "en", "maar", "my", "futhi",
    "و", "من", "في", "انا", "أنا", "عندي", "رقم", "حسابي", "ቁጥር", "ነው", "እና",
}


def _cut_name(value: str) -> str:
    words = value.split()
    out = []
    for w in words:
        low = w.lower().strip(".,")
        if low in _NAME_STOP or low.startswith(("وال", "ولم", "ولا", "ولكن", "وما", "وانا", "وأنا", "وعندي")):
            break
        out.append(w)
    return " ".join(out).rstrip(".")


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class Found:
    kind: str  # CARD | NUMBER | IBAN | EMAIL | SECRET | NAME | ADDRESS | DOC | OTHER
    value: str
    # who found it, for the stats page: "ner/natasha", "ner/spacy-en", "ner/onnx", "ner/rule", "local_llm"
    source: str = field(default="", compare=False)


class Redactor:
    """Replaces personal data with tokens; keeps token -> original in memory (bounded)."""

    TOKEN = re.compile(r"\[(CARD|NUMBER|IBAN|EMAIL|SECRET|NAME|ADDRESS|DOC|OTHER)_([0-9a-f]{6})(?: ([^\]]{0,16}))?\]")

    def __init__(self, secret: bytes | None = None, keep: int = 50_000):
        self._secret = secret or os.urandom(32)
        self._vault: OrderedDict[str, str] = OrderedDict()
        self._tags: dict[str, str] = {}
        self.on_new = None  # callback(token, original): RedisVault persists new entries
        self._keep = keep
        # what the last redact() call masked: (token, kind, detector); read right after the call (it is sync)
        self.last: list[tuple[str, str, str]] = []
        self._src = "regex"

    # ------------------------------------------------------------------ tokens
    def _token(self, kind: str, value: str) -> str:
        tag = hmac.new(self._secret, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()[:6]
        tail = self.tail(kind, value)
        token = f"[{kind}_{tag}{' ' + tail if tail else ''}]"
        new = token not in self._vault
        self._vault[token] = value
        self._vault.move_to_end(token)
        self._tags[tag] = token
        if new and self.on_new is not None:
            self.on_new(token, value)
        self.last.append((token, kind, self._src))
        while len(self._vault) > self._keep:
            old, _ = self._vault.popitem(last=False)
            self._tags.pop(old[old.index("_") + 1:old.index("_") + 7], None)
        return token

    @staticmethod
    def tail(kind: str, value: str) -> str:
        """What the user may see and the model may know: the last 4 digits of a card / number / IBAN."""
        if kind in ("CARD", "NUMBER", "IBAN"):
            digits = re.sub(r"\D", "", value)
            return "****" + digits[-4:] if len(digits) >= 8 else ""
        return ""

    def set_secret(self, secret: bytes) -> None:
        """A persisted secret: the same value keeps the same token after a restart."""
        self._secret = secret

    def preload(self, token: str, value: str) -> None:
        m = self.TOKEN.fullmatch(token)
        if m:
            self._vault[token] = value
            self._tags[m.group(2)] = token

    # ---------------------------------------------------------------- redaction
    def redact(self, text: str | None, extra: list[Found] | tuple[Found, ...] = (), context: bool = True
               ) -> str | None:
        """Rules first, then whatever the local model found (names, addresses ...).

        context=False for the bot's own texts: "Hi! My name is Mariam" is the persona, not personal data.
        """
        self.last = []
        if not text:
            return text
        self._src = "regex"
        out = text
        if context:
            out = _ADDR_CTX.sub(lambda m: m.group("lead") + self._token("ADDRESS", m.group("val").strip())
                                if not self.TOKEN.search(m.group("val")) else m.group(0), out)
            out = _NAME_CTX.sub(self._name, out)
        out = _SECRET.sub(lambda m: m.group(1) + m.group(2) + self._token("SECRET", m.group(3))
                          if not self.TOKEN.fullmatch(m.group(3)) and _looks_secret(m.group(1), m.group(3))
                          else m.group(0), out)
        out = _EMAIL.sub(lambda m: m.group(0) if m.group(0).lower().endswith(PUBLIC_EMAIL_DOMAINS)
                         else self._token("EMAIL", m.group(0)), out)
        out = _IBAN.sub(lambda m: self._token("IBAN", m.group(0)), out)
        out = _DIGITS.sub(self._digits, out)
        for f in sorted(extra, key=lambda x: -len(x.value)):
            v = f.value.strip()
            if len(v) >= 3 and v in out and not self.TOKEN.search(v):
                self._src = f.source or "ner"
                out = out.replace(v, self._token(f.kind if f.kind in _KINDS else "OTHER", v))
        return out

    def _name(self, m: re.Match) -> str:
        name = _cut_name(m.group("val"))
        if not name or self.TOKEN.search(name):
            return m.group(0)
        return m.group("lead") + self._token("NAME", name) + m.group("val")[len(name):]

    def _digits(self, m: re.Match) -> str:
        raw = m.group(0)
        digits = re.sub(r"\D", "", raw)
        if len(digits) < 7:
            return raw
        if re.fullmatch(r"\d{1,2}[.\-]\d{1,2}[.\-]\d{2,4}", raw):  # a date, not a number
            return raw
        kind = "CARD" if luhn_ok(digits) and 13 <= len(digits) <= 19 else "NUMBER"
        return self._token(kind, raw)

    # ----------------------------------------------------------------- restore
    def restore(self, text: str | None) -> str | None:
        """Tokens -> originals. ONLY for data that stays on this server (L1 card)."""
        if not text:
            return text
        return self.TOKEN.sub(lambda m: self._vault.get(m.group(0), m.group(0)), text)

    def display(self, text: str | None) -> str | None:
        """Tokens -> what the user may see in a bot reply: ****1234, or a neutral word."""
        if not text:
            return text
        words = {"EMAIL": "e-mail", "SECRET": "***", "NAME": "", "ADDRESS": "", "DOC": "****", "OTHER": "***"}
        out = self.TOKEN.sub(lambda m: m.group(3) or words.get(m.group(1), "***"), text)

        def loose(m: re.Match) -> str:  # a token the model broke ("[NUMBER_3f9a1c" without the rest)
            token = self._tags.get(m.group(2))
            if token is None:
                return words.get(m.group(1), "***")
            tm = self.TOKEN.fullmatch(token)
            return (tm.group(3) if tm else None) or words.get(m.group(1), "***")
        out = _LOOSE.sub(loose, out)
        out = re.sub(r"[ \t]+([,!.?؟،])", r"\1", out)  # "Thank you, [NAME] !" -> "Thank you, !"
        out = re.sub(r",\s*([!.?؟])", r"\1", out)  # -> "Thank you!"
        return re.sub(r"[ \t]{2,}", " ", out)

    def has_tokens(self, text: str | None) -> bool:
        return bool(text and self.TOKEN.search(text))

    # ------------------------------------------------------------------ stats page
    def original(self, token: str) -> str | None:
        return self._vault.get(token)

    def masked(self, token: str) -> str:
        """A token -> a masked hint of its value for the stats page ("****1111", "И*** П***"); never the value."""
        m = self.TOKEN.fullmatch(token)
        value = self._vault.get(token)
        if m is None or value is None:
            return "***"
        return mask_value(m.group(1), value)

    def preview(self, text: str | None) -> str | None:
        """Redacted text as the external model saw it, tokens shown as [NAME И*** П***] (for the stats page)."""
        if not text:
            return text
        return self.TOKEN.sub(lambda m: f"[{m.group(1)} {self.masked(m.group(0))}]", text)


_LOOSE = re.compile(r"\[?(CARD|NUMBER|IBAN|EMAIL|SECRET|NAME|ADDRESS|DOC|OTHER)_([0-9a-f]{6})\]?(?: \*{4}\d{4}\]?)?")
_KINDS = {"CARD", "NUMBER", "IBAN", "EMAIL", "SECRET", "NAME", "ADDRESS", "DOC", "OTHER"}


def mask_value(kind: str, value: str) -> str:
    """What the stats page may show about a masked value: its shape, not the value."""
    def word(w: str) -> str:
        if not w:
            return w
        if any(c.isdigit() for c in w):
            return "#" * min(len(re.sub(r"\D", "", w)), 4)
        return w[0] + "***"

    if kind in ("CARD", "NUMBER", "IBAN"):
        digits = re.sub(r"\D", "", value)
        return "****" + digits[-4:] if len(digits) >= 8 else "*" * len(digits)
    if kind == "EMAIL" and "@" in value:
        user, _, domain = value.partition("@")
        tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
        return f"{user[:1]}***@{domain[:1]}***.{tld}"
    if kind == "DOC":
        clean = re.sub(r"\W", "", value)
        return "*" * max(len(clean) - 2, 2) + clean[-2:] if len(clean) >= 6 else "*" * len(clean)
    if kind in ("NAME", "ADDRESS", "OTHER"):
        return " ".join(word(w) for w in value.split()[:8]) or "***"
    return "***"  # SECRET: nothing at all


def _looks_secret(keyword: str, value: str) -> bool:
    """"code" / "код" are common words: only a value with digits counts as a secret after them."""
    if keyword.lower() in ("code", "код", "clave", "رمز"):
        return any(c.isdigit() for c in value)
    return True
