FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# OCR for screenshots and scanned PDFs: read on this server only, nothing is sent out (privacy gateway)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng tesseract-ocr-fra tesseract-ocr-rus libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# Old Word .doc files (text only). Separate step: if the package is missing, only .doc is not read (.docx and PDF
# need no system packages, see requirements.txt).
RUN apt-get update && (apt-get install -y --no-install-recommends antiword \
        || echo "WARNING: antiword not installed, .doc attachments are skipped") \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ner.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# Local NER on CPU (privacy gateway): Presidio + spaCy small models, Natasha. ~+450 MB image, ~600 MB RAM.
# Build with --build-arg WITH_NER=0 for regex rules only.
ARG WITH_NER=1
RUN if [ "$WITH_NER" = "1" ]; then pip install --no-cache-dir -r requirements-ner.txt; fi

COPY support_bot ./support_bot
COPY scripts ./scripts

# Optional ONNX NER model for Arabic (multilingual BERT, int8, ~180 MB), downloaded once at build time.
# NER_ONNX_REPO="" skips it; a failed download only means no Arabic NER (rules still mask Arabic data).
ARG NER_ONNX_REPO=Xenova/bert-base-multilingual-cased-ner-hrl
RUN if [ "$WITH_NER" = "1" ] && [ -n "$NER_ONNX_REPO" ]; then \
        python scripts/fetch_ner_model.py --repo "$NER_ONNX_REPO" --out /app/models/ner \
        || echo "WARNING: ONNX NER model not downloaded, Arabic names are masked by rules only"; \
    fi
ENV NER_ONNX_DIR=/app/models/ner

# Arabic and Cyrillic recognition models for the second OCR pass (PaddleOCR PP-OCRv5 mobile, ONNX, ~8 MB each,
# Hugging Face PaddlePaddle/<script>_PP-OCRv5_mobile_rec_onnx). OCR_RAPID_SCRIPTS="" skips them; without them
# Arabic and Cyrillic screens get the Latin model of the package.
ARG OCR_RAPID_SCRIPTS="arabic cyrillic"
RUN mkdir -p /app/models/ocr && for s in $OCR_RAPID_SCRIPTS; do \
        python -c "import sys, urllib.request as u; b='https://huggingface.co/PaddlePaddle/%s_PP-OCRv5_mobile_rec_onnx/resolve/main/' % sys.argv[1]; [u.urlretrieve(b + f, '/app/models/ocr/%s.%s' % (sys.argv[1], f.split('.')[1])) for f in ('inference.onnx', 'inference.yml')]" "$s" \
        || echo "WARNING: $s OCR model not downloaded, the Latin model is used for these screens"; \
    done
ENV OCR_RAPID_MODELS=/app/models/ocr

RUN useradd --create-home bot && mkdir -p /app/logs && chown bot /app/logs
USER bot

EXPOSE 8000
# One process on purpose: dialogue state lives in memory. Parallel users are served by asyncio.
CMD ["python", "-m", "support_bot.demo", "--host", "0.0.0.0", "--port", "8000", "--no-browser"]
