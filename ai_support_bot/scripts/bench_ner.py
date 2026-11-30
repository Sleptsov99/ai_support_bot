"""Speed and memory of the local NER (privacy gateway): python scripts/bench_ner.py [--rounds 50]"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_bot.privacy.ner import NerDetector, _rss_mb, guess_lang

TEXTS = [
    "Здравствуйте, я Иванов Пётр Сергеевич, пополнил через Vodafone Cash 1000 EGP, не пришло",
    "Привет, живу по адресу ул. Ленина, д. 15, кв. 3, Москва. Паспорт 4512 345678",
    "Hi, I am John Smith, my deposit via Vodafone Cash did not arrive, I paid 500 EGP yesterday at 10:30",
    "I paid with M-Pesa to Airtel Money, Mohamed Salah from Cairo, 12 Baker Street",
    "Bonjour, je suis Jean Dupont, mon dépôt Orange Money n'est pas arrivé depuis hier soir",
    "Hola, soy Juan Pérez García, mi depósito con Mercado Pago no llegó, DNI 12345678Z",
    "Merhaba, ben Ahmet Yılmaz, Papara ile yatırdım ama gelmedi. Atatürk Caddesi No:12 Kadıköy",
    "Habari, mimi ni Juma Mwangi, nimeweka pesa kwa M-Pesa haijaingia kwenye akaunti yangu",
    "مرحبا انا محمد احمد، دفعت عن طريق فودافون كاش ولم تصل الفلوس، الرقم القومي 29801011234567",
    "Hello my deposit is not credited, Vodafone Cash, 500 EGP yesterday",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=50)
    a = ap.parse_args()
    rss0 = _rss_mb()
    d = NerDetector.from_env() or NerDetector()
    d.start().result()
    print(f"backends: {', '.join(d.stats.backends) or 'rules only'}")
    print(f"load: {d.stats.load_ms / 1000:.1f} s, RSS {rss0:.0f} -> {d.stats.rss_mb_after_load:.0f} MB "
          f"(+{d.stats.rss_mb_after_load - rss0:.0f} MB)")
    per_lang: dict[str, list[float]] = {}
    for _ in range(a.rounds):
        for t in TEXTS:
            t0 = time.perf_counter()
            d.find_sync(t)
            per_lang.setdefault(guess_lang(t), []).append((time.perf_counter() - t0) * 1000)
    every = sorted(x for v in per_lang.values() for x in v)
    print(f"all: p50 {statistics.median(every):.1f} ms, p95 {every[int(len(every) * 0.95)]:.1f} ms, "
          f"max {every[-1]:.1f} ms, {len(every)} texts")
    for lang, v in sorted(per_lang.items()):
        v.sort()
        print(f"  {lang}: p50 {statistics.median(v):.1f} ms, p95 {v[int(len(v) * 0.95)]:.1f} ms")
    print(f"RSS after the run: {_rss_mb():.0f} MB")
    for t in TEXTS:
        print(f"  {[(f.kind, f.value) for f in d.find_sync(t)]}  <- {t[:60]}")


if __name__ == "__main__":
    main()
