"""Edits of 29.12: the look of a reply that must not depend on the model.

* п.2: every Telegram contact is a clickable link (https://t.me/...), and where a reply gives the Telegram contact
  and an e-mail, Telegram goes first;
* п.4: the menu paths of the full site, the mobile version and the app go on separate lines that start with "•".

The words "on the full site" / "in the app" are known for the languages the model answers in directly (EN, RU, AR, FR,
ES, TR, AZ). The other languages are translated from an English reply that is already laid out.
"""
from __future__ import annotations

import re

PAYMENT_BOT = "https://t.me/AVAPayment_bot"
AGENT_BOT = "https://t.me/payment_assistment_avabet_bot"
AFFILIATE_MANAGER = "https://t.me/Layla_Affilate_AVA"

# any spelling of the account -> the link; the old affiliate contact is replaced (п.5.2.3)
_TELEGRAM = {"avapayment_bot": PAYMENT_BOT, "payment_assistment_avabet_bot": AGENT_BOT,
             "layla_affilate_ava": AFFILIATE_MANAGER, "affiliate_support_ava": AFFILIATE_MANAGER,
             "ava_managment": AGENT_BOT}
_ACCOUNT = re.compile(
    r"<?(?:(?:https?://)?(?:www\.)?(?:t\.me|telegram\.me)/@?|@)(" + "|".join(_TELEGRAM) + r")(?![A-Za-z0-9_])/?>?", re.I)
_LINK = r"https://t\.me/\w+"
_MAIL = r"<?[\w.+-]+@ava\.bet>?"


def telegram_links(text: str) -> str:
    """"@AVAPayment_bot" / "t.me/AVAPayment_bot" -> "https://t.me/AVAPayment_bot"."""
    out = _ACCOUNT.sub(lambda m: _TELEGRAM[m.group(1).lower()], text)
    out = re.sub(rf"(?<=[^\s(\[«\"'<])({_LINK})", r" \1", out)  # "على@AVAPayment_bot"
    # a full stop or an Arabic comma right after the link can be taken by the chat for a part of the address
    out = re.sub(rf"({_LINK})(?=[،؛؟])", r"\1 ", out)
    return re.sub(rf"({_LINK})\.(?=\s*(?:\n|$))", r"\1", out)


_OR = re.compile(r"(?<!\w)(or|and|или|либо|и|أو|او|و|ou|et|o|y|veya|ya da|və ya|və|au|na|of|noma|же)(?!\w)", re.I)
_MAIL_THEN_LINK = re.compile(rf"(<?payment-support@ava\.bet>?)([^\n.!?؟]{{1,60}}?)({re.escape(PAYMENT_BOT)})", re.I)
_LEAD = re.compile(r"^\s*(?:\d+[.)]|[•\-–—*])?\s*")


def telegram_first(text: str) -> str:
    """The payment contacts: Telegram, then the e-mail (in one sentence or on neighbouring lines)."""
    def swap(m: re.Match) -> str:
        word = _OR.search(m.group(2))
        if word:
            return f"{m.group(3)} {word.group(1)} {m.group(1)}"
        gap = m.group(2)
        return f"{m.group(3)}{gap}{m.group(1)}" if not re.search(r"\w", gap) else f"{m.group(3)}, {m.group(1)}"

    text = re.sub(r"(ava\.bet>?) (?=[،؛؟])", r"\1", _MAIL_THEN_LINK.sub(swap, text))
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if not re.search(_MAIL, line) or PAYMENT_BOT in line:
            continue
        j = next((k for k in range(i + 1, min(i + 3, len(lines))) if lines[k].strip()), None)
        if j is None or PAYMENT_BOT not in lines[j] or re.search(_MAIL, lines[j]):
            continue
        a, b = _LEAD.match(line).end(), _LEAD.match(lines[j]).end()
        if len(line[a:]) > 90 or len(lines[j][b:]) > 90:
            continue  # sentences, not a list of contacts
        lines[i], lines[j] = line[:a] + lines[j][b:], lines[j][:b] + line[a:]
    return "\n".join(lines)


# ------------------------------------------------------------------------------- menu paths

_FULL = (
    r"(?:on|in|via|for)\s+(?:the\s+|a\s+)?(?:full|desktop|web)[\s-]+(?:version|site|website)"
    r"(?:\s+of\s+the\s+(?:site|website))?|(?:the\s+)?(?:full|desktop)[\s-]+(?:version|site)(?:\s+of\s+the\s+(?:site|website))?|"
    r"on\s+(?:the\s+|a\s+|your\s+)?(?:website|site|computer|desktop|pc)|"
    r"(?:на|в)\s+(?:полной|десктопной|компьютерной)\s+версии(?:\s+сайта)?|полная\s+версия(?:\s+сайта)?|"
    r"на\s+(?:полном\s+)?сайте|на\s+компьютере|"
    r"(?:(?:في|على|عبر|من)\s+)?(?:ال)?(?:نسخة|نسخه|إصدار|اصدار)\s+(?:ال)?(?:كاملة|كامله|كامل|كمبيوتر)"
    r"(?:\s+(?:من|لل|ل)\s*(?:ال)?موقع)?|(?:في|على|عبر)\s+(?:ال)?موقع(?:\s+الكامل)?(?!\s+(?:ال)?(?:موبايل|محمول|جوال))|"
    r"(?:sur|dans)\s+(?:la\s+)?version\s+(?:complète|web|bureau|ordinateur)(?:\s+du\s+site)?|"
    r"sur\s+(?:le\s+site(?:\s+complet)?|ordinateur)|"
    r"en\s+la\s+versi[oó]n\s+(?:completa|web|de\s+escritorio)(?:\s+del\s+sitio)?|en\s+el\s+sitio(?:\s+web)?|"
    r"(?:sitenin\s+)?(?:tam|masaüstü)\s+(?:sürüm|site|versiyon)\w*|web\s+sitesinde|(?:saytın\s+)?tam\s+versiya\w*")
_MOBILE = (
    r"(?:on|in|via|for)\s+(?:the\s+|a\s+)?mobile\s+(?:version|site|website|web)(?:\s+of\s+the\s+(?:site|website))?|"
    r"(?:the\s+)?mobile\s+version(?:\s+of\s+the\s+(?:site|website))?|on\s+(?:a\s+|your\s+|the\s+)?(?:phone|mobile)|"
    r"(?:на|в)\s+мобильной\s+версии(?:\s+сайта)?|мобильная\s+версия(?:\s+сайта)?|на\s+телефоне|"
    r"(?:(?:في|على|عبر|من)\s+)?(?:ال)?(?:نسخة|نسخه|إصدار|اصدار|موقع)\s+(?:على\s+)?(?:ال)?(?:موبايل|محمول|محمولة|جوال|هاتف)"
    r"(?:\s+(?:من|لل|ل)\s*(?:ال)?موقع)?|(?:على|في)\s+(?:ال)?(?:موبايل|جوال|هاتف)|"
    r"(?:sur|dans)\s+(?:la\s+)?version\s+mobile(?:\s+du\s+site)?|sur\s+mobile|"
    r"en\s+la\s+versi[oó]n\s+m[oó]vil(?:\s+del\s+sitio)?|en\s+el\s+m[oó]vil|"
    r"(?:sitenin\s+)?mobil\s+(?:sürüm|versiyon|site|versiya)\w*")
_APP = (
    r"(?:in|on|via|for)\s+(?:the\s+|our\s+)?(?:mobile\s+|android\s+|ios\s+)?app(?:lication)?|"
    r"в\s+(?:мобильн\w+\s+|android-)?приложени\w+|"
    r"(?:في|على|عبر|من)\s+(?:ال)?(?:تطبيق|ابلكيشن|أبلكيشن)|"
    r"(?:dans|sur|via)\s+l['’]appli(?:cation)?(?:\s+mobile)?|en\s+la\s+(?:aplicaci[oó]n|app)(?:\s+m[oó]vil)?|"
    r"(?:mobil\s+)?uygulama(?:da|sında|mızda)?|(?:mobil\s+)?tətbiq\w*")
_PLATFORM = re.compile(rf"(?<!\w)و?(?P<label>(?P<full>{_FULL})|(?P<mobile>{_MOBILE})|(?P<app>{_APP}))(?!\w)", re.I)
_ARROW = re.compile(r"[ \t]*[→➔➜➝⟶▶►][ \t]*")
_HAS_PATH = re.compile(r"[►◄←]")
_HYPHEN_PATH = re.compile(r"(?<=\S) [-–—] (?=[^\W\d_a-zа-яё])")  # "My Account - History": the next word is a section name
_BULLET = re.compile(r"^\s*(?:[•\-–—*▪●]\s*)?")
_AFTER_LABEL = re.compile(
    r"^[\s:,\-–—]*(?:(?:please\s+)?(?:go\s+to|open|tap|visit)|(?:перейдите|зайдите|откройте|нажмите)(?:\s+(?:в|на))?|в\s+раздел\w*|"
    r"(?:اذهب|إذهب|ادخل|انتقل|روح)\s+(?:إلى|الى|على|ل)|افتح|allez\s+dans|ouvrez|ve\s+a|abre)?[\s:,\-–—]*", re.I)
_CONNECTOR = re.compile(r"[\s,;،؛]*(?:(?<!\w)(?:or|and|или|либо|а|и|أو|او|و|ou|et|o|y|veya|ve|və)[\s,]*)?$", re.I)
_TAIL = re.compile(r"(?<=[.!?؟])\s+(?=\S)")


def _segments(line: str) -> tuple[str, list[str], str] | None:
    """(what goes before, the paths with their platforms, what goes after), None if the line has no such path."""
    marks = list(_PLATFORM.finditer(line))
    found: list[str] = []
    start = None
    for i, m in enumerate(marks):
        start = m if start is None else start
        end = marks[i + 1].start() if i + 1 < len(marks) else len(line)
        body = line[m.end():end]
        body = body[_AFTER_LABEL.match(body).end():]
        if not _HAS_PATH.search(body):
            body = _HYPHEN_PATH.sub(" ► ", body)
            if not _HAS_PATH.search(body):
                continue  # "on the site and in the app: A ► B" is one item
        found.append((start.start(), line[start.start("label"):m.end()], body))
        start = None
    if not found:
        return None
    head = line[:found[0][0]]
    items, after = [], ""
    for n, (_, label, body) in enumerate(found):
        if n == len(found) - 1:
            arrow = max(body.rfind(c) for c in "►◄←")
            stop = _TAIL.search(body, arrow)
            if stop:
                body, after = body[:stop.start()], body[stop.end():]
        items.append(f"• {label[:1].lower()}{label[1:]}: {_CONNECTOR.sub('', body.strip()).rstrip('.')}")
    return head, items, after


def split_paths(text: str) -> str:
    """"on the full site A ► B; in the app C ► D" -> every version on its own line with "•" (two versions or more)."""
    text = _ARROW.sub(" ► ", text)
    parsed = [(line, _segments(line)) for line in text.split("\n")]
    if sum(len(s[1]) for _, s in parsed if s) < 2:
        return text
    out: list[tuple[str, str]] = []  # (kind, line)
    for line, seg in parsed:
        if seg is None:
            out.append(("text", line))
            continue
        head, items, after = seg
        head = head[_BULLET.match(head).end():] if not re.search(r"\w", head) else head
        head = _CONNECTOR.sub("", head).rstrip(" \t-–—(") if re.search(r"\w", head) else ""
        if head:
            out.append(("text", head if head.endswith((":", ".", "!", "?", "؟")) else head + ":"))
        out += [("path", x) for x in items]
        if after.strip():
            out += [("text", ""), ("text", after.strip())]
    lines: list[str] = []
    for i, (kind, line) in enumerate(out):  # no empty lines inside the list
        if not line.strip() and 0 < i < len(out) - 1 and out[i + 1][0] == "path" and (
                out[i - 1][0] == "path" or out[i - 1][1].rstrip().endswith(":")):
            continue
        lines.append(line)
    return "\n".join(lines)


def tidy(text: str) -> str:
    return split_paths(telegram_first(telegram_links(text)))
