"""Local NER on CPU: names, addresses and document numbers that the regex rules cannot catch.

Runs inside the bot process, nothing leaves the server, no GPU and no separate service:

* Presidio Analyzer + spaCy small models: ``en_core_web_sm``, ``fr_core_news_sm``, ``es_core_news_sm`` and the
  multilingual ``xx_ent_wiki_sm`` (Turkish, Swahili and other Latin-script languages);
* Natasha (Slovnet NER, ~30 MB) for Russian;
* optional ONNX token-classification model (multilingual BERT / XLM-R NER, int8) for Arabic and as a second
  opinion for tr / sw / unknown languages: a folder with ``model*.onnx``, ``tokenizer.json`` and ``config.json``
  (``scripts/fetch_ner_model.py`` downloads one).

Plus language-independent rules for document numbers (passport / national ID / DNI / kimlik / الرقم القومي ...)
and street addresses (street word + house number). A bare city or country is NOT masked: the bot needs it.

Payment method names (Vodafone Cash, M-Pesa, Orange Money, ...), the site name and greetings are never masked.
Each backend that fails to load is switched off with a warning; if nothing loads, the rules still work.

Env (all optional):
  PRIVACY_NER        1 (default) = on, 0 = regex rules only
  NER_SPACY_MODELS   en:en_core_web_sm,fr:fr_core_news_sm,es:es_core_news_sm,xx:xx_ent_wiki_sm
  NER_NATASHA        1 (default) = Natasha for Russian
  NER_ONNX_DIR       folder of the ONNX model, default models/ner (skipped if it does not exist)
  NER_ONNX_LANGS     languages sent to the ONNX model, default ar,tr,sw,xx
  NER_MIN_SCORE      0.6
  NER_TIMEOUT_MS     2000: a slower answer is dropped (rules only for that text)
  NER_THREADS        2: CPU threads of the ONNX model
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import resource
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..monitoring import record_ner
from .redact import Found

log = logging.getLogger(__name__)
logging.getLogger("presidio-analyzer").setLevel(logging.WARNING)  # one INFO line per recognizer otherwise

DATA = Path(__file__).resolve().parent.parent / "data"
DEFAULT_SPACY = "en:en_core_web_sm,fr:fr_core_news_sm,es:es_core_news_sm,xx:xx_ent_wiki_sm"

# ------------------------------------------------------------------------------------------- allow-lists
# A span with any of these words is not a person: payment methods and brands (the bot must see them).
_BRANDS_EXTRA = {
    "avabet", "ava", "bet", "uplatform", "consultant", "mpesa", "m-pesa", "vodacom", "vodafone", "etisalat", "orange",
    "instapay", "fawry", "airtel", "tigo", "halopesa", "mtn", "momo", "zamtel", "wave", "opay", "palmpay", "papara",
    "visa", "mastercard", "usdt", "tether", "binance", "skrill", "neteller", "payeer", "perfect", "money", "cash",
    "pay", "wallet", "bank", "crypto", "telegram", "whatsapp", "google", "apple", "android", "iphone", "samsung",
    "фодафон", "водафон", "мпеса", "сбер", "сбербанк", "тинькофф", "киви", "юмани",
    "فودافون", "كاش", "اورانج", "أورانج", "اتصالات", "انستاباي", "إنستاباي", "فوري", "ميزة", "بنك", "محفظة", "فيزا",
}
# A span made only of these words is not a person ("Hola", "Bonjour", "Merhaba" are often tagged PER).
_SOFT = {
    "hi", "hello", "hey", "dear", "sir", "madam", "thanks", "thank", "please", "ok", "okay", "support", "admin",
    "operator", "agent", "bro", "brother", "hola", "buenas", "buenos", "gracias", "señor", "senor", "bonjour",
    "salut", "merci", "monsieur", "madame", "merhaba", "selam", "selamlar", "teşekkürler", "tesekkurler", "abi",
    "kardeşim", "habari", "jambo", "mambo", "asante", "sana", "ndugu", "salam", "salaam", "assalamu", "alaikum",
    "yes", "no", "bot", "да", "нет", "сэр", "бот", "клиент", "оператору", "менеджер",
    "привет", "здравствуйте", "здрасте", "добрый", "день", "вечер", "спасибо", "пожалуйста", "оператор",
    "مرحبا", "السلام", "عليكم", "شكرا", "اهلا", "أهلا", "استاذ", "أستاذ", "يا", "حضرتك",
    "deposit", "withdrawal", "withdraw", "account", "balance", "bonus", "promo", "dépôt", "retrait", "depósito",
    "retiro", "para", "yatırım", "çekim", "депозит", "вывод", "пополнение",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today", "yesterday",
}


def _brand_words() -> set[str]:
    words = set(_BRANDS_EXTRA)
    try:
        geo = json.loads((DATA / "payment_methods.json").read_text(encoding="utf-8")).get("geo", {})
    except (OSError, ValueError):
        geo = {}
    for g in geo.values():
        for methods in g.values():
            if isinstance(methods, list):
                for m in methods:
                    for w in re.split(r"[\s()/,]+", str(m).lower()):
                        if len(w) >= 3:
                            words.add(w)
    return words


# ------------------------------------------------------------------------------------- rules: documents
_DOC_LEAD = (
    r"passport(?: number| no\.?| #)?|national id(?: number| no\.?)?|id card(?: number| no\.?)?|identity card|"
    r"driver'?s licen[cs]e|driving licen[cs]e|licen[cs]e number|\bnin\b|\bssn\b|social security(?: number)?|"
    r"tax id|"
    r"паспорт(?:а|е)?(?: серия)?|серия(?: и номер)?|номер паспорта|удостоверени[ея] личности|водительск\w+ (?:удостоверени\w+|прав\w*)|"
    r"\bинн\b|\bснилс\b|id[- ]?карт\w*|"
    r"passeport|carte d['’]identit[ée]|\bcni\b|num[ée]ro d['’]identit[ée]|permis de conduire|"
    r"pasaporte|\bdni\b|\bnie\b|c[ée]dula(?: de identidad)?|documento de identidad|licencia de conducir|"
    r"pasaport(?: no| numaras[ıi])?|kimlik(?: no| numaras[ıi]| kart[ıi])?|\btc(?: kimlik)?(?: no)?\b|\btckn\b|ehliyet|"
    r"kitambulisho(?: cha taifa)?|namba ya kitambulisho|\bnida\b|pasipoti|leseni ya udereva|"
    r"الرقم القومي|رقم قومي|رقم الهوية|بطاقة الهوية|البطاقة الشخصية|جواز(?: ال)?سفر|رقم الجواز|رخصة القيادة|الهوية"
)
_DOC = re.compile(
    rf"(?:{_DOC_LEAD})\s*(?:(?:number|no\.?|num|номер|№|n°|numéro|número|numaras[ıi]|رقم|ni|is|est|es|это|:|-|—|#)\s*)*"
    r"(?P<val>(?:[A-Za-zА-Яа-я]{1,3}[ \-]?)?[A-Za-zА-Яа-я0-9]*\d[A-Za-zА-Яа-я0-9]*"
    r"(?:[ \-][A-Za-zА-Яа-я0-9]*\d[A-Za-zА-Яа-я0-9]*){0,3})(?![\w\-])",
    re.IGNORECASE,
)

# ------------------------------------------------------------------------------------- rules: addresses
_W1 = r"[^\W\d_][\w'’\-]*"
_CAP = r"(?-i:[A-ZÀ-ÖØ-ÞА-ЯЁİ][\w'’\-]*)"
_NUM = r"\d{1,5}[a-zA-Zа-яА-Я]?(?:/\d{1,4})?"
_HOUSE = rf"(?:,?\s*(?:д\.|дом|кв\.|квартира|корп\.|стр\.|apt\.?|flat|n°|no[.:]?|nº|№|daire|kat|bina)?\s*{_NUM})"
_STREET_BEFORE = (  # the street word comes first: "ул. Ленина 5", "rue de la Paix", "شارع التحرير"
    r"ул\.|улица|пр-т|просп\.|проспект|пер\.|переулок|шоссе|бульвар|наб\.|набережная|"
    r"rue|avenue|boulevard|bd\.?|all[ée]e|impasse|chemin|"
    r"calle|c/|avenida|avda\.?|av\.|paseo|plaza|carrera|"
    r"mtaa wa|barabara ya|"
    r"شارع|ميدان"
)
_STREET_AFTER = (  # the street word comes after the name: "Baker Street 12", "Atatürk Caddesi No:5"
    r"street|st\.|road|rd\.|avenue|ave\.?|lane|ln\.|drive|boulevard|blvd\.?|highway|"
    r"caddesi|cad\.|cd\.|sokak|sokağı|sok\.|sk\.|mahallesi|mah\.|bulvarı|"
    r"street ya|road ya"
)
_ADDRESS = re.compile(
    rf"(?:{_NUM},?\s+)?(?:(?:{_STREET_BEFORE})\s*(?:{_W1}\s*){{1,4}}|(?:{_CAP}\s+){{1,3}}(?:{_STREET_AFTER}))"
    rf"(?:{_HOUSE})*",
    re.IGNORECASE,
)
_LATIN_CYR = re.compile(r"[A-Za-zÀ-ɏЀ-ӿ]")
_UPPER = re.compile(r"(?:^|\s)[A-ZÀ-ÖØ-ÞА-ЯЁ]")


# ----------------------------------------------------------------------------------- language routing
_STOP = {
    "en": {"the", "my", "is", "i", "and", "to", "not", "it", "you", "have", "did", "was", "please", "money", "with"},
    "fr": {"le", "la", "les", "je", "mon", "est", "pas", "et", "de", "un", "une", "mes", "que", "bonjour", "avec"},
    "es": {"el", "la", "los", "mi", "es", "no", "y", "de", "que", "un", "una", "hola", "por", "con", "dinero"},
    "tr": {"ve", "bir", "bu", "ben", "benim", "değil", "ile", "için", "ama", "merhaba", "para", "hesap", "yok"},
    "sw": {"na", "ya", "wa", "ni", "kwa", "za", "mimi", "pesa", "habari", "sijapokea", "nime", "hapana", "tafadhali"},
}


def guess_lang(text: str) -> str:
    """Script first (Cyrillic -> ru, Arabic -> ar), then a few function words; unknown -> 'xx'."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "xx"
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters)
    arb = sum("؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ" for c in letters)
    if cyr >= len(letters) * 0.3:
        return "ru"
    if arb >= len(letters) * 0.3:
        return "ar"
    if re.search(r"[ğışİĞŞ]", text):
        return "tr"
    words = re.findall(r"[^\W\d_]+", text.lower())
    best, score = "xx", 0
    for lang, stop in _STOP.items():
        s = sum(w in stop for w in words)
        if s > score:
            best, score = lang, s
    return best


# ---------------------------------------------------------------------------------------- spans
@dataclass
class Span:
    kind: str  # NAME | LOCATION | ADDRESS | DOC
    start: int
    end: int
    score: float
    source: str


# ---------------------------------------------------------------------------------------- backends
class _Presidio:
    """Presidio AnalyzerEngine with spaCy small models (only the NER pipe is loaded: fast and small)."""

    def __init__(self, models: dict[str, str]):
        import spacy
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import SpacyNlpEngine
        from presidio_analyzer.predefined_recognizers import SpacyRecognizer

        loaded: dict[str, object] = {}
        for lang, name in models.items():
            try:
                loaded[lang] = spacy.load(name, exclude=["parser", "lemmatizer", "senter", "morphologizer",
                                                         "tagger", "attribute_ruler", "tok2vec_parser"])
            except OSError as exc:
                log.warning("NER: spaCy model %s for %s is not installed (%s)", name, lang, exc)
        if not loaded:
            raise RuntimeError("no spaCy model")

        class _Engine(SpacyNlpEngine):
            def load(self_inner):  # models are already loaded above (with fewer pipes)
                self_inner.nlp = dict(loaded)

        engine = _Engine(models=[{"lang_code": lang, "model_name": models[lang]} for lang in loaded])
        engine.load()
        registry = RecognizerRegistry(supported_languages=list(loaded))
        for lang in loaded:  # only the NER of spaCy: cards / phones / e-mails are the regex rules' job
            registry.add_recognizer(SpacyRecognizer(supported_language=lang,
                                                    supported_entities=["PERSON", "LOCATION"]))
        self.analyzer = AnalyzerEngine(nlp_engine=engine, registry=registry, supported_languages=list(loaded))
        self.langs = set(loaded)

    def __call__(self, text: str, lang: str) -> list[Span]:
        lang = lang if lang in self.langs else "xx" if "xx" in self.langs else None
        if lang is None:
            return []
        out = []
        for r in self.analyzer.analyze(text, language=lang, entities=["PERSON", "LOCATION"]):
            out.append(Span("NAME" if r.entity_type == "PERSON" else "LOCATION", r.start, r.end, r.score,
                            f"spacy-{lang}"))
        return out


class _Natasha:
    def __init__(self):
        from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter

        self.Doc = Doc
        self.segmenter = Segmenter()
        self.tagger = NewsNERTagger(NewsEmbedding())

    def __call__(self, text: str, lang: str) -> list[Span]:
        doc = self.Doc(text)
        doc.segment(self.segmenter)
        doc.tag_ner(self.tagger)
        return [Span("NAME" if s.type == "PER" else "LOCATION", s.start, s.stop, 0.85, "natasha")
                for s in doc.spans if s.type in ("PER", "LOC")]


class _Onnx:
    """Any HF token-classification model exported to ONNX (BERT / XLM-R), run with onnxruntime, no torch."""

    def __init__(self, path: Path, threads: int):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        files = [path / "onnx" / "model_quantized.onnx", path / "model_quantized.onnx", path / "onnx" / "model.onnx",
                 path / "model.onnx"]
        model = next((f for f in files if f.exists()), None)
        if model is None:
            raise FileNotFoundError(f"no model*.onnx in {path}")
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        self.labels = {int(k): v for k, v in cfg["id2label"].items()}
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.enable_truncation(max_length=min(int(cfg.get("max_position_embeddings", 512)), 512))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.name = model.name

    def __call__(self, text: str, lang: str) -> list[Span]:
        np = self.np
        enc = self.tok.encode(text)
        feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
                "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.array([enc.type_ids], dtype=np.int64)
        logits = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0][0]
        e = np.exp(logits - logits.max(-1, keepdims=True))
        probs = e / e.sum(-1, keepdims=True)
        return decode_bio(text, enc.offsets, enc.word_ids, probs.argmax(-1).tolist(), probs.max(-1).tolist(),
                          self.labels)


def decode_bio(text: str, offsets, word_ids, label_ids, scores, labels: dict[int, str]) -> list[Span]:
    """Sub-tokens -> words (label of the first sub-token) -> B-/I- runs -> character spans of PER / LOC."""
    words: list[list] = []  # [start, end, label, score]
    last = None
    for (s, e), w, lid, sc in zip(offsets, word_ids, label_ids, scores):
        if w is None or e <= s:
            continue
        if w == last and words:
            words[-1][1] = e
            continue
        last = w
        words.append([s, e, labels.get(lid, "O"), sc])
    spans: list[Span] = []
    cur = None
    for s, e, lab, sc in words:
        prefix, _, typ = lab.partition("-") if "-" in lab else ("B", "", lab)
        if typ.upper() in ("PER", "PERSON", "LOC", "LOCATION", "GPE"):
            kind = "NAME" if typ.upper().startswith("PER") else "LOCATION"
            joined = cur is not None and cur[0] == kind and prefix.upper() == "I" and not text[cur[2]:s].strip(" -")
            if joined:
                cur[2], cur[3] = e, cur[3] + [sc]
                continue
            if cur:
                spans.append(Span(cur[0], cur[1], cur[2], sum(cur[3]) / len(cur[3]), "onnx"))
            cur = [kind, s, e, [sc]]
        else:
            if cur:
                spans.append(Span(cur[0], cur[1], cur[2], sum(cur[3]) / len(cur[3]), "onnx"))
            cur = None
    if cur:
        spans.append(Span(cur[0], cur[1], cur[2], sum(cur[3]) / len(cur[3]), "onnx"))
    return spans


# ---------------------------------------------------------------------------------------- detector
@dataclass
class NerStats:
    calls: int = 0
    timeouts: int = 0
    errors: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    load_ms: float = 0.0
    rss_mb_after_load: float = 0.0
    backends: list[str] = field(default_factory=list)


class NerDetector:
    def __init__(self, spacy_models: dict[str, str] | None = None, natasha: bool = True,
                 onnx_dir: str | Path | None = None, onnx_langs: tuple[str, ...] = ("ar", "tr", "sw", "xx"),
                 min_score: float = 0.6, timeout: float = 2.0, threads: int = 2, cache: int = 2000):
        self.spacy_models = spacy_models if spacy_models is not None else _parse_models(DEFAULT_SPACY)
        self.use_natasha = natasha
        self.onnx_dir = Path(onnx_dir) if onnx_dir else None
        self.onnx_langs = set(onnx_langs)
        self.min_score = min_score
        self.timeout = timeout
        self.threads = threads
        self.brands = _brand_words()
        self.stats = NerStats()
        self._presidio = self._natasha = self._onnx = None
        self._cache: OrderedDict[str, tuple[Found, ...]] = OrderedDict()
        self._cache_size = cache
        # spaCy is not thread-safe: one worker thread does all NER, the event loop never waits on the CPU
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ner")
        self._loaded = threading.Event()
        self._load_future = None

    @classmethod
    def from_env(cls) -> NerDetector | None:
        if os.environ.get("PRIVACY_NER", "1").strip().lower() in ("0", "false", "no", "off", ""):
            return None
        onnx_dir = os.environ.get("NER_ONNX_DIR", "models/ner").strip()
        return cls(
            spacy_models=_parse_models(os.environ.get("NER_SPACY_MODELS", DEFAULT_SPACY)),
            natasha=os.environ.get("NER_NATASHA", "1").strip() not in ("0", "false", "no", "off"),
            onnx_dir=onnx_dir or None,
            onnx_langs=tuple(x.strip() for x in os.environ.get("NER_ONNX_LANGS", "ar,tr,sw,xx").split(",")
                             if x.strip()),
            min_score=float(os.environ.get("NER_MIN_SCORE", "0.6")),
            timeout=float(os.environ.get("NER_TIMEOUT_MS", "2000")) / 1000,
            threads=int(os.environ.get("NER_THREADS", "2")),
        )

    # --------------------------------------------------------------------------------------- loading
    def start(self):
        """Start loading the models in the NER thread (returns at once)."""
        if self._load_future is None:
            self._load_future = self._pool.submit(self._load)
        return self._load_future

    async def wait_ready(self, timeout: float = 120.0) -> None:
        fut = self.start()
        try:
            await asyncio.wait_for(asyncio.wrap_future(fut), timeout)
        except (TimeoutError, Exception) as exc:  # noqa: BLE001 - never stop the bot because of NER
            log.warning("NER is not ready (%s): rules only until it is", exc)

    def _load(self) -> None:
        t0 = time.perf_counter()
        if self.spacy_models:
            try:
                self._presidio = _Presidio(self.spacy_models)
                self.stats.backends.append("presidio+spacy:" + ",".join(sorted(self._presidio.langs)))
            except Exception as exc:  # noqa: BLE001
                log.warning("NER: Presidio/spaCy is off: %s", exc)
        if self.use_natasha:
            try:
                self._natasha = _Natasha()
                self.stats.backends.append("natasha:ru")
            except Exception as exc:  # noqa: BLE001
                log.warning("NER: Natasha is off: %s", exc)
        if self.onnx_dir is not None and self.onnx_dir.exists():
            try:
                self._onnx = _Onnx(self.onnx_dir, self.threads)
                self.stats.backends.append(f"onnx:{self.onnx_dir.name}/{self._onnx.name}:" +
                                           ",".join(sorted(self.onnx_langs)))
            except Exception as exc:  # noqa: BLE001
                log.warning("NER: ONNX model in %s is off: %s", self.onnx_dir, exc)
        self.stats.load_ms = (time.perf_counter() - t0) * 1000
        self.stats.rss_mb_after_load = _rss_mb()
        self._loaded.set()
        log.info("NER loaded in %.1fs, RSS %.0f MB: %s", self.stats.load_ms / 1000, self.stats.rss_mb_after_load,
                 ", ".join(self.stats.backends) or "no models (document / address rules only)")

    @property
    def ready(self) -> bool:
        return self._loaded.is_set()

    # --------------------------------------------------------------------------------------- finding
    async def find(self, text: str | None) -> list[Found]:
        """Names / addresses / documents in a user's text. Never raises; [] (rules only) on timeout or error."""
        if not text or not re.search(r"[^\W\d_]{2,}", text):
            return []
        hit = self._cache.get(text)
        if hit is not None:
            self._cache.move_to_end(text)
            return list(hit)
        self.start()
        ready = self.ready
        t0 = time.perf_counter()
        fut = self._pool.submit(self.find_sync, text)
        try:
            found = await asyncio.wait_for(asyncio.wrap_future(fut), self.timeout)
        except TimeoutError:
            self.stats.timeouts += 1
            record_ner((time.perf_counter() - t0) * 1000, "timeout", ready)
            log.warning("NER timed out after %.1fs: rules only for this message", self.timeout)
            return []
        except Exception as exc:  # noqa: BLE001
            self.stats.errors += 1
            record_ner((time.perf_counter() - t0) * 1000, "error", ready)
            log.warning("NER failed: %s", exc)
            return []
        record_ner((time.perf_counter() - t0) * 1000, "ok", ready)
        self._cache[text] = tuple(found)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return found

    def find_sync(self, text: str, lang: str | None = None) -> list[Found]:
        if not self._loaded.is_set():
            if self._load_future is None:
                self._load()
            else:
                self._loaded.wait()
        t0 = time.perf_counter()
        lang = lang or guess_lang(text)
        spans = [s for s in self.spans(text, lang)]
        out, seen = [], set()
        for s in spans:
            value = text[s.start:s.end].strip()
            if value and (s.kind, value) not in seen:
                seen.add((s.kind, value))
                out.append(Found(s.kind, value, source=f"ner/{s.source}"))
        dt = (time.perf_counter() - t0) * 1000
        self.stats.calls += 1
        self.stats.total_ms += dt
        self.stats.max_ms = max(self.stats.max_ms, dt)
        return out

    def spans(self, text: str, lang: str) -> list[Span]:
        raw: list[Span] = []
        if self._presidio is not None and not (lang == "ru" and self._natasha is not None) and lang != "ar":
            raw += self._presidio(text, lang)
        if self._natasha is not None and lang == "ru":
            raw += self._natasha(text, lang)
        if self._onnx is not None and lang in self.onnx_langs:
            raw += self._onnx(text, lang)
        names = [s for s in (self._clean_name(text, s) for s in raw if s.kind == "NAME") if s is not None]
        locs = [s for s in raw if s.kind == "LOCATION" and s.score >= self.min_score]
        rules = [Span("DOC", m.start("val"), m.end("val"), 1.0, "rule") for m in _DOC.finditer(text)
                 if len(re.sub(r"\W", "", m.group("val"))) >= 4]
        addresses = [Span("ADDRESS", m.start(), m.end(), 1.0, "rule") for m in _ADDRESS.finditer(text)
                     if not self._brand(m.group(0))]
        # a city / district right next to a street is part of the address; alone it is not personal data
        for loc in locs:
            for a in addresses:
                gap = text[min(a.end, loc.end):max(a.start, loc.start)]
                if loc.start < a.end + 4 and loc.end > a.start - 4 and len(gap.strip(" ,")) == 0:
                    a.start, a.end = min(a.start, loc.start), max(a.end, loc.end)
        return _no_overlap(rules + addresses + names)

    def _brand(self, value: str) -> bool:
        return any(w in self.brands for w in re.findall(r"[^\W_][\w\-]*", value.lower()))

    def _clean_name(self, text: str, s: Span) -> Span | None:
        if s.score < self.min_score:
            return None
        # a name does not cross a separator: "Юсеф · Депозит → ..." -> "Юсеф"
        end = s.start + len(re.split(r"[·•→|\[\]{}<>/\\\n]", text[s.start:s.end], maxsplit=1)[0])
        # trim greetings / service words at both ends: "Hola Juan" -> "Juan"
        tokens = [(m.start() + s.start, m.end() + s.start, m.group(0))
                  for m in re.finditer(r"[^\s,.;:!?()«»\"]+", text[s.start:end])]
        while tokens and tokens[0][2].lower().strip("'’-") in _SOFT:
            tokens.pop(0)
        while tokens and tokens[-1][2].lower().strip("'’-") in _SOFT:
            tokens.pop()
        if not tokens:
            return None
        value = text[tokens[0][0]:tokens[-1][1]]
        if self._brand(value) or not any(c.isalpha() for c in value):
            return None
        letters = sum(c.isalpha() for c in value)
        if _LATIN_CYR.search(value):
            # Latin / Cyrillic: a name is written with a capital letter; lowercase NER hits are mostly noise
            if letters < 3 or not _UPPER.search(" " + value):
                return None
        elif letters < 2:
            return None
        return Span("NAME", tokens[0][0], tokens[-1][1], s.score, s.source)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def _no_overlap(spans: list[Span]) -> list[Span]:
    """Rules first, then longer spans; a span inside an already taken one is dropped."""
    taken: list[Span] = []
    for s in sorted(spans, key=lambda x: (x.source != "rule", -(x.end - x.start))):
        if all(s.end <= t.start or s.start >= t.end for t in taken):
            taken.append(s)
    return sorted(taken, key=lambda x: x.start)


def _parse_models(spec: str) -> dict[str, str]:
    out = {}
    for part in spec.split(","):
        if ":" in part:
            lang, name = part.split(":", 1)
            if lang.strip() and name.strip():
                out[lang.strip()] = name.strip()
    return out


def _rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
