"""Retest 11.12 п.5: the wallet number of the player is checked by the format of its method.

"010456" for Vodafone Cash or "4212" for Etisalat Cash went to the L1 card: the colleague could not find the payment
by it. A number that does not fit the method is not written down; the bot asks again and says how many digits the
number of this method has ("Номер Vodafone Cash состоит из 11 цифр").

The rules live in ``data/wallet_formats.json`` (draft by the numbering plans of each GEO, to be replaced by the rules
of the payment bot). Only the digits are checked here, nothing is looked up.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALIAS = re.compile(r"^(?=.*[A-Za-z])[A-Za-z0-9._@-]{6,40}$")  # "juan.perez.mp", "name@instapay", "JO94CBJO..."


@dataclass(frozen=True)
class WalletCheck:
    ok: bool
    value: str | None = None  # the number as the player wrote it, when it is valid
    method: str | None = None  # the method the rule is for ("Vodafone Cash"), None = the GEO in general
    digits: tuple[int, ...] = ()  # allowed lengths of the local number
    example: str | None = None

    def hint(self) -> str:
        """"the Vodafone Cash number has 11 digits" - for the composer, in English (it writes the player's language)."""
        if not self.digits:
            return "the number looks incomplete"
        n = " or ".join(str(x) for x in self.digits[:3]) if len(self.digits) <= 3 else \
            f"{min(self.digits)}–{max(self.digits)}"
        whose = f"a {self.method} number" if self.method else "a wallet number of this country"
        return f"{whose} has {n} digits" + (f" (like {self.example})" if self.example else "")


def load_formats(path: Path = DATA / "wallet_formats.json") -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _norm(name: str | None) -> str:
    return re.sub(r"\s*\(.*\)$", "", (name or "")).strip().lower()


def rule_for(formats: dict, geo: str | None, method: str | None) -> tuple[dict | None, str | None]:
    """The rule of the method in the GEO, else of the GEO ('*'), else the default; and the method name it is for."""
    if _norm(method) in {_norm(m) for m in formats.get("skip_methods", ())}:
        return None, method
    rules = (formats.get("geo") or {}).get((geo or "").upper()) or {}
    for name, rule in rules.items():
        if name != "*" and _norm(name) == _norm(method):
            return rule, name
    known = method if method and len(method) < 40 and "receipt" not in method.lower() else None
    if "*" in rules:
        return rules["*"], known
    return formats.get("_default"), known


def check_wallet(formats: dict, geo: str | None, method: str | None, text: str) -> WalletCheck:
    """Does ``text`` hold a wallet number of ``method`` in ``geo``? A number with the country code in front
    ("+20 101 234 5678") is the same as the local one ("0101 234 5678")."""
    rule, name = rule_for(formats, geo, method)
    raw = (text or "").translate(_INDIC).strip()
    if rule is None:  # crypto / "other method": an address or anything the player has
        return WalletCheck(ok=bool(raw), value=raw[:120] or None, method=name)
    digits_allowed = tuple(int(x) for x in rule.get("digits") or ())
    example = rule.get("example")
    bad = WalletCheck(ok=False, method=name, digits=digits_allowed, example=example)
    if rule.get("alias") and _ALIAS.match(raw.replace(" ", "")):
        return WalletCheck(ok=True, value=raw, method=name)
    # the longest run of digits with spaces / dashes / dots inside: "010 1234 5678", "+20-101-234-5678"
    runs = [re.sub(r"\D", "", m) for m in re.findall(r"\+?\d[\d\s\-.()]*\d|\d", raw)]
    number = max(runs, key=len, default="")
    if not number:
        return bad
    candidates = [number]
    cc = str(rule.get("country_code") or "")
    for code in filter(None, (cc, "00" + cc if cc else "")):
        if number.startswith(code) and len(number) > len(code) + 6:
            rest = number[len(code):]
            candidates += [rest, "0" + rest]  # +20 10..., 0020 10... -> 010...
    if not number.startswith("0"):
        candidates.append("0" + number)  # "712 345 678" in Tanzania: the leading 0 of the local number left out
    prefixes = tuple(rule.get("prefixes") or ())
    for c in candidates:
        if len(c) in digits_allowed and (not prefixes or c.startswith(prefixes)):
            return WalletCheck(ok=True, value=raw[:60], method=name, digits=digits_allowed, example=example)
    return bad
