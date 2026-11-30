"""Privacy gateway: personal data never leaves the server towards the external LLM (DeepSeek / Claude).

* ``redact``  - rules in code: card numbers (Luhn), CVV / PIN / passwords / SMS codes, phones, wallets and account
  numbers, IBAN, e-mails. Each value becomes a token like ``[CARD_3f9a1c ****1234]``; the original stays in a
  local vault on this server.
* ``ner`` - local NER on CPU inside this process (Presidio + spaCy, Natasha, optional ONNX model): names, street
  addresses and document numbers without a "my name is" hint; payment method names are never masked.
* ``local_model`` - optional local model (e.g. Inkling-2-Mini behind vLLM / llama.cpp / Ollama, OpenAI-compatible
  API): finds what rules cannot (names, addresses, document numbers written in words) and reads screenshots.
* ``gateway`` - wraps the external LLM and the translator: every text that goes out is redacted, values the
  model extracts (wallet number, account number) are restored locally for the L1 card, tokens in replies are
  shown to the user as ``****1234``.
* ``ocr`` - without a GPU: Tesseract OCR on the server + rules read receipts / error screens.
* ``documents`` - PDF (text layer or rendered scanned pages) and Word (.docx text + pictures, .doc via antiword)
  are read on this server by the same readers; only the description goes out.
* ``media`` - screenshots, PDF and Word files are downloaded from Consultant and read ONLY by the local model; the external model
  gets a short redacted description ("Vodafone Cash receipt, 1000 EGP, 15.11 08:40, status: successful").
"""
from .gateway import PrivateLLM, PrivateTranslator
from .media import MediaReader
from .ocr import OcrReader
from .redact import Redactor

__all__ = ["MediaReader", "OcrReader", "PrivateLLM", "PrivateTranslator", "Redactor"]
