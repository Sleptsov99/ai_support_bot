"""Wraps the external LLM and translator: nothing personal goes out, extracted values are restored locally."""
from __future__ import annotations

import logging
from collections import OrderedDict
from dataclasses import replace

from ..core.actions import Option
from ..core.llm import Analysis, AnalyzeRequest, Composed, ComposeRequest, Turn
from ..monitoring import MONITOR, record_pii
from .local_model import LocalModel
from .ner import NerDetector
from .redact import Found, Redactor

log = logging.getLogger(__name__)


class PrivateLLM:
    def __init__(self, inner, redactor: Redactor, local: LocalModel | None = None, local_text: bool = False,
                 ner: NerDetector | None = None):
        self.inner = inner
        self.r = redactor
        self.local = local if local_text else None
        self.finder = Finder(ner, self.local)

    async def _text(self, text: str | None) -> str | None:
        if not text:
            return text
        found = await self.finder.find(text)
        out = self.r.redact(text, found)
        report(self.r, out)
        return out

    async def _history(self, history: tuple[Turn, ...]) -> tuple[Turn, ...]:
        # user turns: rules + NER (cached, so each text is checked once); the same value always gets the same token.
        # The local LLM only checks new messages (slow): its findings for earlier turns come from the cache.
        out = []
        for t in history:
            if t.role == "bot":
                out.append(Turn(t.role, self.r.redact(t.text, context=False) or ""))
            else:
                out.append(Turn(t.role, self.r.redact(t.text, await self.finder.find(t.text, local=False)) or ""))
        return tuple(out)

    async def analyze(self, req: AnalyzeRequest) -> Analysis:
        safe = replace(req, text=await self._text(req.text) or "", history=await self._history(req.history),
                       previous_contact=self.r.redact(req.previous_contact))
        a = await self.inner.analyze(safe)
        # values stay on this server (L1 card): restore the originals
        details = {k: self._restore(v, safe.text) for k, v in a.payment_details.items()}
        return replace(a, payment_details=details, account_number=self._restore(a.account_number, safe.text))

    def _restore(self, value: str | None, sent: str) -> str | None:
        """The model may copy the whole token, only its tag or only "****2785": map it back to the original."""
        if not value:
            return value
        restored = self.r.restore(value)
        if restored != value:
            return restored
        for m in self.r.TOKEN.finditer(sent):
            tag, tail = m.group(2), (m.group(3) or "")
            if tag in value or (tail and tail.lstrip("*") and tail.lstrip("*") in value):
                return self.r.restore(m.group(0))
        return value

    async def compose(self, req: ComposeRequest) -> Composed:
        safe = replace(
            req, user_text=await self._text(req.user_text) or "", history=await self._history(req.history),
            previous_bot_texts=tuple(self.r.redact(t, context=False) or "" for t in req.previous_bot_texts),
            facts=tuple(self.r.redact(f, context=False) or "" for f in req.facts),
            previous_contact=self.r.redact(req.previous_contact), fix_hint=self.r.redact(req.fix_hint))
        c = await self.inner.compose(safe)
        return Composed(self.r.display(c.text) or "", c.result,
                        tuple(Option(o.id, self.r.display(o.label) or o.label) for o in c.options))

    async def localize(self, labels: list[str], language: str) -> list[str]:
        return await self.inner.localize(labels, language)

    async def aclose(self) -> None:
        if hasattr(self.inner, "aclose"):
            await self.inner.aclose()


class PrivateTranslator:
    def __init__(self, inner, redactor: Redactor, ner: NerDetector | None = None, finder: Finder | None = None):
        self.inner = inner
        self.r = redactor
        self.finder = finder or Finder(ner, None)

    async def to_pivot(self, text: str, pivot: str, hint_language: str | None = None) -> tuple[str, str | None]:
        # the translated text goes on to the model: keep the tokens
        safe = self.r.redact(text, await self.finder.find(text)) or ""
        report(self.r, safe)
        return await self.inner.to_pivot(safe, pivot, hint_language)

    async def from_pivot(self, texts: list[str], pivot: str, target: str) -> list[str]:
        out = await self.inner.from_pivot([self.r.redact(t, context=False) or "" for t in texts], pivot, target)
        return [self.r.display(t) or "" for t in out]


class Finder:
    """What the rules cannot catch: local NER (CPU, ms) + optional local LLM. Cached per text (bounded)."""

    def __init__(self, ner: NerDetector | None, local: LocalModel | None, size: int = 2000):
        self.ner = ner
        self.local = local
        self._cache: OrderedDict[str, tuple[Found, ...]] = OrderedDict()
        self._size = size

    async def find(self, text: str | None, local: bool = True) -> list[Found]:
        if not text or (self.ner is None and self.local is None):
            return []
        hit = self._cache.get(text)
        if hit is not None:
            self._cache.move_to_end(text)
            return list(hit)
        found = list(await self.ner.find(text)) if self.ner is not None else []
        if self.local is not None and local:
            found += await self.local.find_pii(text)
        elif self.local is not None:
            return found  # not cached: the local model has not checked this text yet
        self._cache[text] = tuple(found)
        while len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return found


def report(r: Redactor, redacted: str | None) -> None:
    """What the last redact() of the user's text masked -> the turn record (/admin/stats). Never raises.

    Only masked hints go there ("****1111", "И*** П***"); the original only with ADMIN_PII_RAW=1 (memory only).
    A value inside an "[attached ...]" line came from a screenshot / PDF / Word file (OCR or the local model).
    """
    try:
        if not r.last:
            return
        attached = set()
        for line in (redacted or "").splitlines():
            if line.lstrip().startswith("[attached"):
                attached.update(m.group(0) for m in r.TOKEN.finditer(line))
        entries = []
        for token, kind, detector in r.last:
            e = {"kind": kind, "detector": detector, "origin": "attachment" if token in attached else "message",
                 "masked": r.masked(token), "token": token[:token.index("_") + 7] + "]"}
            if MONITOR.pii_raw:
                e["value"] = r.original(token)
            entries.append(e)
        record_pii(entries, r.preview(redacted))
    except Exception:  # stats must never break a turn
        log.debug("cannot report masked values", exc_info=True)
