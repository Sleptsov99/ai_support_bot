"""Download an ONNX token-classification NER model for the privacy gateway (Arabic and other languages).

    python scripts/fetch_ner_model.py                       # default: multilingual BERT NER (ar en fr es ...), int8
    python scripts/fetch_ner_model.py --repo <hf repo> --out models/ner

The repo must contain config.json (id2label), tokenizer.json and onnx/model_quantized.onnx (or onnx/model.onnx),
like the Xenova/* exports on Hugging Face. Your own XLM-R export works the same way, see DEPLOY.md:
    optimum-cli export onnx --model Davlan/xlm-roberta-base-ner-hrl --task token-classification models/ner
Runs once at build / deploy time; the bot itself never goes to the internet for NER.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx

DEFAULT_REPO = "Xenova/bert-base-multilingual-cased-ner-hrl"


def fetch(repo: str, out: Path, quantized: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    models = ["onnx/model_quantized.onnx", "onnx/model.onnx"] if quantized else ["onnx/model.onnx"]
    with httpx.Client(follow_redirects=True, timeout=600, headers=headers) as http:
        for name in ["config.json", "tokenizer.json", None]:
            for candidate in ([name] if name else models):
                target = out / candidate
                target.parent.mkdir(parents=True, exist_ok=True)
                url = f"{base}/{repo}/resolve/main/{candidate}"
                with http.stream("GET", url) as r:
                    if r.status_code == 404 and name is None:
                        continue
                    r.raise_for_status()
                    tmp = target.with_suffix(target.suffix + ".part")
                    with open(tmp, "wb") as f:
                        f.writelines(r.iter_bytes(1 << 20))
                    tmp.rename(target)
                print(f"{candidate}: {target.stat().st_size / 1e6:.1f} MB")
                break
            else:
                raise SystemExit(f"{repo}: no ONNX model found")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=os.environ.get("NER_ONNX_REPO") or DEFAULT_REPO)
    ap.add_argument("--out", default=os.environ.get("NER_ONNX_DIR") or "models/ner")
    ap.add_argument("--full-precision", action="store_true", help="model.onnx instead of the int8 one")
    a = ap.parse_args()
    try:
        fetch(a.repo, Path(a.out), quantized=not a.full_precision)
    except (httpx.HTTPError, OSError) as exc:
        print(f"could not download {a.repo}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
