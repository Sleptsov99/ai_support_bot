"""Local NER on CPU (Presidio + spaCy, Natasha, ONNX): names / addresses / documents never reach the external LLM."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import time

import pytest

from support_bot.core.llm import AnalyzeRequest, Composed, ComposeRequest, FakeLLM, Task, Turn
from support_bot.privacy import PrivateLLM, PrivateTranslator, Redactor
from support_bot.privacy.ner import NerDetector, decode_bio, guess_lang
from support_bot.privacy.redact import Found


def _has(*modules: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in modules)


SPACY = _has("presidio_analyzer", "en_core_web_sm", "fr_core_news_sm", "es_core_news_sm", "xx_ent_wiki_sm")
NATASHA = _has("natasha")
needs_spacy = pytest.mark.skipif(not SPACY, reason="presidio / spaCy models are not installed")
needs_natasha = pytest.mark.skipif(not NATASHA, reason="natasha is not installed")


@pytest.fixture(scope="module")
def rules_only() -> NerDetector:
    d = NerDetector(spacy_models={}, natasha=False, onnx_dir=None)
    d.start().result()
    return d


@pytest.fixture(scope="module")
def full() -> NerDetector:
    if not (SPACY and NATASHA):
        pytest.skip("NER models are not installed")
    d = NerDetector(onnx_dir=None)
    d.start().result()
    return d


def kinds(found: list[Found]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for f in found:
        out.setdefault(f.kind, []).append(f.value)
    return out


# --------------------------------------------------------------------------------- routing and decoding

@pytest.mark.parametrize("text,lang", [
    ("Здравствуйте, депозит не пришёл", "ru"), ("مرحبا لم يصل الإيداع", "ar"),
    ("Hi, my deposit did not arrive", "en"), ("Bonjour, mon dépôt n'est pas arrivé", "fr"),
    ("Hola, mi depósito no llegó", "es"), ("Merhaba, para yatırdım ama gelmedi", "tr"),
    ("Habari, nimeweka pesa kwa M-Pesa", "sw"), ("12345", "xx"),
])
def test_guess_lang(text, lang):
    assert guess_lang(text) == lang


def test_decode_bio_merges_subtokens_and_words():
    text = "ana Mohamed Ahmed min Cairo"
    # tokens: ana | Mo ##hamed | Ahmed | min | Cairo
    offsets = [(0, 0), (0, 3), (4, 6), (6, 11), (12, 17), (18, 21), (22, 27), (0, 0)]
    word_ids = [None, 0, 1, 1, 2, 3, 4, None]
    labels = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-LOC"}
    ids = [0, 0, 1, 2, 2, 0, 3, 0]
    spans = decode_bio(text, offsets, word_ids, ids, [1.0, 0.9, 0.95, 0.5, 0.85, 0.99, 0.9, 1.0], labels)
    assert [(s.kind, text[s.start:s.end]) for s in spans] == [("NAME", "Mohamed Ahmed"), ("LOCATION", "Cairo")]
    assert spans[0].score == pytest.approx(0.9)  # word scores: first sub-token of each word


# --------------------------------------------------------------------------------- rules (no models)

@pytest.mark.parametrize("text,doc", [
    ("My passport number is AB1234567 and I live in Lagos", "AB1234567"),
    ("паспорт 4512 345678, выдан вчера", "4512 345678"),
    ("DNI 12345678Z", "12345678Z"),
    ("TC kimlik no: 12345678901", "12345678901"),
    ("namba ya kitambulisho 19900101-12345", "19900101-12345"),
    ("الرقم القومي 29801011234567", "29801011234567"),
    ("numéro de carte d'identité : X4R12345", "X4R12345"),
])
def test_document_numbers(rules_only, text, doc):
    assert doc in kinds(rules_only.find_sync(text)).get("DOC", [])


@pytest.mark.parametrize("text,addr", [
    ("живу по адресу ул. Ленина, д. 15, кв. 3", "ул. Ленина, д. 15, кв. 3"),
    ("I live at 12 Baker Street", "12 Baker Street"),
    ("J'habite 12 rue de la Paix", "12 rue de la Paix"),
    ("vivo en calle Mayor 5", "calle Mayor 5"),
    ("Atatürk Caddesi No:12 Kadıköy", "Atatürk Caddesi No:12"),
    ("انا ساكن في شارع التحرير 5", "شارع التحرير 5"),
])
def test_street_addresses(rules_only, text, addr):
    assert addr in kinds(rules_only.find_sync(text)).get("ADDRESS", [])


@pytest.mark.parametrize("text", [
    "Deposit via Vodafone Cash 1000 EGP did not arrive, I am in Cairo",
    "my promo code WELCOME does not work, account id 4521",
    "retrait Orange Money en attente depuis hier",
])
def test_rules_do_not_touch_ordinary_messages(rules_only, text):
    assert rules_only.find_sync(text) == []


# --------------------------------------------------------------------------------- models

@needs_spacy
@needs_natasha
@pytest.mark.parametrize("text,name", [
    ("Здравствуйте, я Иванов Пётр Сергеевич, пополнил через Vodafone Cash", "Иванов Пётр Сергеевич"),
    ("Hi, I am John Smith, my deposit via Vodafone Cash did not arrive", "John Smith"),
    ("Bonjour, je suis Jean Dupont, mon dépôt Orange Money n'est pas arrivé", "Jean Dupont"),
    ("Hola, soy Juan Pérez García, mi depósito con Mercado Pago no llegó", "Juan Pérez García"),
    ("Merhaba, ben Ahmet Yılmaz, Papara ile yatırdım ama gelmedi", "Ahmet Yılmaz"),
    ("Habari, mimi ni Juma Mwangi, nimeweka pesa kwa M-Pesa haijaingia", "Juma Mwangi"),
])
def test_names_in_languages(full, text, name):
    assert kinds(full.find_sync(text)).get("NAME") == [name]


@needs_spacy
@needs_natasha
@pytest.mark.parametrize("text", [
    "Hello my deposit is not credited, Vodafone Cash, 500 EGP yesterday",
    "Bonjour, retrait Orange Money en attente depuis hier",
    "Hola, pagué con Mercado Pago y no llegó",
    "Merhaba, Papara ile yatırdım",
    "Habari, nimeweka pesa kwa M-Pesa (Vodacom) na Airtel Money",
    "депозит через M-Pesa не дошел, я из Каира",
    "J'ai payé avec Wave hier, rien",
])
def test_payment_methods_greetings_and_cities_are_not_masked(full, text):
    assert full.find_sync(text) == []


@needs_spacy
def test_city_next_to_a_street_joins_the_address(full):
    found = kinds(full.find_sync("I live in Cairo, 12 Baker Street"))
    assert any("Baker Street" in a and "Cairo" in a for a in found.get("ADDRESS", []))


@needs_spacy
@needs_natasha
def test_latency_and_memory(full):
    texts = ["Hi, I am John Smith, my deposit via Vodafone Cash did not arrive",
             "Здравствуйте, я Иванов Пётр, пополнил через Vodafone Cash 1000 EGP, не пришло",
             "Merhaba, ben Ahmet Yılmaz, Papara ile yatırdım ama gelmedi"] * 10
    t0 = time.perf_counter()
    for t in texts:
        full.find_sync(t)
    per_text_ms = (time.perf_counter() - t0) * 1000 / len(texts)
    assert per_text_ms < 100, per_text_ms  # measured ~2-6 ms on 4 vCPU
    assert full.stats.rss_mb_after_load < 1500


# --------------------------------------------------------------------------------- ONNX backend

@pytest.mark.skipif(not _has("onnx", "onnxruntime", "tokenizers", "numpy"), reason="onnx tools are not installed")
def test_onnx_backend_end_to_end(tmp_path):
    """A tiny hand-made token-classification model: checks tokenizer / session / BIO plumbing, not quality."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "انا": 4, "محمد": 5, "احمد": 6, "من": 7, "القاهرة": 8,
             "فودافون": 9, "كاش": 10}
    labels = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC", "B-ORG", "I-ORG"]
    table = np.full((len(vocab), len(labels)), -5.0, dtype=np.float32)
    table[:, 0] = 5.0
    for tok, lab in (("محمد", 1), ("احمد", 2), ("القاهرة", 3), ("فودافون", 5), ("كاش", 6)):
        table[vocab[tok]] = -5.0
        table[vocab[tok], lab] = 5.0
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "input_ids"], ["logits"], axis=0)], "ner",
        [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, None]),
         helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, None, len(labels)])],
        [helper.make_tensor("table", TensorProto.FLOAT, table.shape, table.flatten().tolist())])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    (tmp_path / "onnx").mkdir()
    onnx.save(model, str(tmp_path / "onnx" / "model_quantized.onnx"))
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text(json.dumps({"id2label": dict(enumerate(labels))}))

    d = NerDetector(spacy_models={}, natasha=False, onnx_dir=tmp_path, onnx_langs=("ar",))
    d.start().result()
    assert any(b.startswith("onnx:") for b in d.stats.backends)
    found = d.find_sync("انا محمد احمد من القاهرة، فودافون كاش")
    assert found == [Found("NAME", "محمد احمد")]  # the city alone and the payment method stay


def test_broken_models_fall_back_to_rules(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    d = NerDetector(spacy_models={"en": "no_such_model_sm"}, natasha=False, onnx_dir=tmp_path)
    d.start().result()
    assert d.stats.backends == [] and d.ready
    assert kinds(d.find_sync("passport AB1234567")) == {"DOC": ["AB1234567"]}


# --------------------------------------------------------------------------------- gateway

class StubNer:
    def __init__(self, found: dict[str, list[Found]], delay: float = 0.0):
        self.found, self.delay, self.calls = found, delay, 0

    async def find(self, text):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return [f for key, fs in self.found.items() if key in text for f in fs]


class Spy(FakeLLM):
    def __init__(self):
        super().__init__()
        self.seen: list[str] = []

    async def analyze(self, req: AnalyzeRequest):
        self.seen.append(json.dumps([req.text, [t.text for t in req.history]], ensure_ascii=False))
        return await super().analyze(req)

    async def compose(self, req: ComposeRequest):
        self.seen.append(json.dumps([req.user_text, [t.text for t in req.history]], ensure_ascii=False))
        return Composed("OK.", "Partial")


async def test_gateway_masks_ner_findings_in_text_history_and_compose():
    spy = Spy()
    ner = StubNer({"Ahmed": [Found("NAME", "Ahmed Mostafa")], "Tahrir": [Found("ADDRESS", "5 Tahrir street")]})
    llm = PrivateLLM(spy, Redactor(secret=b"k"), ner=ner)
    await llm.analyze(AnalyzeRequest(text="I am Ahmed Mostafa, deposit via Vodafone Cash",
                                     history=(Turn("user", "I live at 5 Tahrir street"), Turn("bot", "Hi! I'm Omar"))))
    await llm.compose(ComposeRequest(task=Task.ANSWER, persona=None, language="en",  # type: ignore[arg-type]
                                     user_text="I am Ahmed Mostafa, deposit via Vodafone Cash",
                                     history=(Turn("user", "I live at 5 Tahrir street"),)))
    seen = " ".join(spy.seen)
    assert "Ahmed" not in seen and "Tahrir" not in seen
    assert "Vodafone Cash" in seen and "Omar" in seen and "[NAME_" in seen
    assert ner.calls == 2  # one NER run per distinct text, then the cache


async def test_translator_masks_ner_findings():
    class T:
        async def to_pivot(self, text, pivot, hint_language=None):
            return text, "sw"

    t = PrivateTranslator(T(), Redactor(secret=b"k"), ner=StubNer({"Juma": [Found("NAME", "Juma Mwangi")]}))
    out, _ = await t.to_pivot("mimi ni Juma Mwangi, M-Pesa", "en")
    assert "Juma" not in out and "M-Pesa" in out


async def test_ner_timeout_falls_back_to_rules(rules_only):
    d = NerDetector(spacy_models={}, natasha=False, onnx_dir=None, timeout=0.05)
    d.start().result()
    d.find_sync = lambda text, lang=None: time.sleep(0.3) or [Found("NAME", "X Y")]  # type: ignore[method-assign]
    assert await d.find("Hi, I am John Smith") == []
    assert d.stats.timeouts == 1
    d.close()


async def test_real_detector_through_the_gateway(full):
    spy = Spy()
    llm = PrivateLLM(spy, Redactor(secret=b"k"), ner=full)
    await llm.analyze(AnalyzeRequest(text="Здравствуйте, я Иванов Пётр Сергеевич, пополнил Vodafone Cash 1000 EGP"))
    assert "Иванов" not in spy.seen[0] and "Vodafone Cash" in spy.seen[0] and "1000 EGP" in spy.seen[0]
