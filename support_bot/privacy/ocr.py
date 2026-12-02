"""Screenshots without a GPU: Tesseract OCR on this server + rules (no model, ~1-2 s per picture).

Returns the same structure as LocalModel.read_image, so MediaReader works with either. The OCR text itself is
never sent anywhere: only the fields below, and numbers are cut to the last 4 digits.
Env: OCR_LANGS (default "ara+eng+fra+rus"), OCR_TIMEOUT (seconds, default 20), OCR_MIN_CONF (default 50: words
Tesseract is less sure about are dropped - on a photo without text it "reads" noise like "ee le 2 |").
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
from pathlib import Path

from .redact import luhn_ok

log = logging.getLogger(__name__)

_DATA = Path(__file__).resolve().parents[1] / "data" / "payment_methods.json"
# Letter codes must stand alone: "Table 2" is not "LE 2" (a photo of a cupcake once became "amount: le 2")
_CURRENCY = (r"(?:(?<![^\W\d_])(?:EGP|LE|NGN|KES|KSh|TZS|TSh|ZMW|GHS|XOF|CFA|FCFA|CDF|ARS|USD|USDT|KGS|сом|ETB|ZAR|TRY|"
             r"AZN|SAR|JOD|جنيه|جنيها|جنيهات|ريال|naira|pounds?|cedis?|shillings?|francs?|kwacha|фунт\w*)(?![^\W\d_])|"
             r"E£|GH₵|ج\.م|₦|\$|₺)")
_AMOUNT = re.compile(rf"(?:{_CURRENCY}\s*(\d[\d\s.,]{{0,12}}\d|\d))|(?:(\d[\d\s.,]{{0,12}}\d|\d)\s*{_CURRENCY})", re.I)
_TIME = r"\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?[Mm]\.?)?"
_DATETIME = re.compile(rf"\b\d{{1,4}}[./-]\d{{1,2}}[./-]\d{{1,4}}(?:[ ,T]+(?:at\s+)?{_TIME})?|\b{_TIME}(?![\d/.-])", re.I)
_MONTHS = (r"jan(?:uary|vier)?|feb(?:ruary)?|févr(?:ier)?|mar(?:ch|s)?|apr(?:il)?|avr(?:il)?|may|mai|june?|juin|"
           r"july?|juil(?:let)?|aug(?:ust)?|août|sept?(?:ember|embre)?|oct(?:ober|obre)?|nov(?:ember|embre)?|"
           r"dec(?:ember)?|déc(?:embre)?")
# "8 September 2026, 9:27 PM" / "Sep 8, 2026 9:27 PM"
_DATE_WORDS = re.compile(
    rf"\b(?:\d{{1,2}}\s+(?:{_MONTHS})\.?(?:,?\s+\d{{4}})?|(?:{_MONTHS})\.?\s+\d{{1,2}}(?:,?\s+\d{{4}})?)"
    rf"(?:,?\s+(?:at\s+|à\s+)?{_TIME})?", re.I)
_BARE_TIME = re.compile(rf"^\s*{_TIME}\s*$", re.I)
_SUCCESS = re.compile(r"success|successful|completed|approved|done|confirmed|confirmé|ناجح|بنجاح|تمت|تم بنجاح|"
                      r"تم تحويل|تم ارسال|تم إرسال|umetuma|umelipa|imethibitishwa|réussi|effectué|exitos|успешно|"
                      r"выполнен|одобрен", re.I)
_FAILED = re.compile(r"fail|declined|rejected|error|insufficient|cancel|فشل|مرفوض|خطأ|رصيد غير كاف|échou|refus|error|"
                     r"ошибк|отклон", re.I)
_PENDING = re.compile(r"pending|processing|in progress|قيد|جار|en cours|pendiente|в обработке|ожида", re.I)
_RECEIPT = re.compile(r"receipt|transfer|transaction|reference|ref\.?|sent|إيصال|تحويل|عملية|رقم مرجعي|reçu|transfert|"
                      r"recibo|чек|перевод|квитанц|umetuma|umepokea|kumbukumbu|muamala", re.I)
_WITHDRAW = re.compile(r"withdraw|payout|سحب|retrait|retiro|вывод", re.I)
_DEPOSIT = re.compile(r"deposit|top ?up|إيداع|ايداع|شحن|dépôt|recharge|depósito|депозит|пополн", re.I)
_ID_DOC = re.compile(r"passport|national id|identity card|date of birth|بطاقة الرقم القومي|جواز سفر|تاريخ الميلاد|passeport|carte d.identit|pasaporte|паспорт|дата рождения", re.I)
_SENDER = re.compile(r"(?:from|sender|من|المرسل|de la part|expéditeur|от|отправитель|wallet(?: number)?|wallet no\.?|"
                     r"رقم المحفظة|номер кошелька)\s*:?\s*\+?([\d \-]{7,20}\d)", re.I)
# Tesseract gives an Arabic line right to left: "01001982785 من:" - the number comes before the label
_SENDER_RTL = re.compile(r"\+?(\d[\d \-]{6,19}\d)\s*(?:من|المرسل)\s*:")
_DIGITS = re.compile(r"\d[\d \-]{11,22}\d")
_BIDI = re.compile("[‎‏‪-‮⁦-⁩؜]")

# Retest 30.11: what is NOT a receipt although it has a method, an amount or a status on it
# п.2: the pop-up of a USSD code (operators do not accept it), a draft SMS typed by the player himself
_USSD = re.compile(r"\bUSSD\b|\*\d{1,4}(?:\*\d*)*#|(?:ادخل|أدخل|إدخل)\s+(?:الرقم السري|الرمز السري|رقمك السري)|"
                   r"enter (?:your |the )?(?:pin|secret code|mpin)|entrez (?:votre |le )?code|введите pin|"
                   r"(?:cancel|إلغاء|الغاء|annuler|отмена|ghairi)\b.{0,40}\b(?:send|إرسال|ارسال|ok|reply|رد|envoyer|"
                   r"отправ|tuma)", re.I)
# Retest 30.11, hard set: a sent SMS of the player / a chat where he SAYS he paid is not a message from the wallet
_SENT_BY_PLAYER = re.compile(r"\bdelivered\b|\bsent\s+\d{1,2}:\d{2}|\bread\s+\d{1,2}:\d{2}|تم التسليم|تم التوصيل|"
                             r"تمت القراءة|доставлено|прочитано|\bdistribué\b|imefika", re.I)
_CHAT_APP = re.compile(r"whats\s?app|telegram|messenger|\bviber\b|\bonline\b|last seen|typing\.\.\.|"
                       r"\btype a message\b|آخر ظهور|متصل الآن|اكتب رسالة|был\(а\) в сети|в сети|печатает|"
                       r"écrire un message|en ligne|\bvu à\b", re.I)
_FIRST_PERSON_PAID = re.compile(r"\bi (?:have |just )?(?:sent|paid|transferred|deposited)\b|حولت|حولتلك|بعتلك|"
                                r"دفعت|я (?:отправил|перевел|перевёл|оплатил)|j'ai (?:envoyé|payé)|"
                                r"nimetuma|nimelipa", re.I)
_DRAFT = re.compile(r"\bdraft\b|مسودة|مسوده|черновик|brouillon|borrador|rasimu", re.I)
# п.1-3: pages of the AvaBet site (method list, deposit form, request page, errors and rules)
_BRAND = re.compile(r"ava\s?\.?\s?bet", re.I)
_SITE = re.compile(r"number for transfer|number to transfer|رقم التحويل|номер для перевода|"
                   r"choose (?:a |the )?(?:deposit |withdrawal |payment )?method|select (?:a |the )?(?:deposit |"
                   r"withdrawal |payment )?method|withdraw funds|deposit funds|my (?:withdrawal|deposit)s?|"
                   r"(?:withdrawal|deposit) (?:requests?|history)|اختر طريقة|طلبات السحب|سجل السحب|"
                   r"choisissez (?:une |la )?méthode|méthode de retrait|выберите (?:способ|метод)|заявки на вывод", re.I)
_FORM_HINT = re.compile(r"\bmin(?:imum)?\b|\bmax(?:imum)?\b|الحد الأدنى|الحد الادنى|الحد الأقصى|الحد الاقصى|"
                        r"минимум|максимум|минимальн|максимальн|enter (?:the )?amount|أدخل المبلغ|ادخل المبلغ|"
                        r"введите сумму|montant minimum|montant maximum", re.I)
# a line whose amount is not the amount of the operation: a hint, a limit, the balance, a fee
_NOT_AMOUNT_LINE = re.compile(rf"{_FORM_HINT.pattern}|limit|lim[ií]te|balance|solde|salio|رصيد|баланс|остаток|"
                              r"\bfee\b|frais|رسوم|комисс|\bada\b", re.I)
_SITE_ERROR = re.compile(r"limit\w*\s+(?:is\s+)?(?:exceed|reach)|exceed\w*|reached\b.{0,30}limit|not allowed|"
                         r"try again|réessayer|intente de nuevo|попробуйте (?:снова|позже|еще)|حاول مرة|حاول مره|"
                         r"حاول لاحق|"
                         r"only\b.{0,60}\bsame\b|same (?:payment )?method|unable to|invalid|denied|"
                         r"فشل|تجاوز|غير مسموح|غير متاح|نفس الطريقة|نفس طريقة|الحد اليومي|"
                         r"превышен|лимит|только тем же|недоступ|dépassé|limite atteinte|même méthode|"
                         r"insufficient|declined|rejected|error|erreur|ошибк|отклон|refus|échou", re.I)
_REQUESTS = re.compile(r"(?:withdrawal|deposit) (?:requests|history)|my (?:withdrawal|deposit)s|طلبات السحب|"
                       r"سجل السحب|заявки на вывод|история (?:вывод|операц)", re.I)
_OUTGOING = re.compile(r"تم تحويل|تم ارسال|تم إرسال|قمت بتحويل|حولت|\bsent to\b|transferred to|you (?:have )?sent|"
                       r"transfer to|paid to|umetuma|umelipa|imetumwa|imelipwa|vous avez envoyé|transfert .{0,20}vers|переведено|"
                       r"отправлено|^\s*to\s*:|^\s*إلى\s*:|^\s*الى\s*:", re.I | re.M)
_INCOMING = re.compile(r"received from|you (?:have )?received|umepokea|imepokelewa|تم استلام|استلمت|استقبلت|تم إضافة|umepokea|"
                       r"vous avez reçu|получено|зачислено|поступил", re.I)
_TXN_ID = re.compile(r"(?:ref(?:erence)?|transaction(?: id)?|trans(?:action)? id|txn(?: id)?|trx(?: id)?|"
                     r"kumbukumbu(?: no\.?)?|رقم العملية|رقم مرجعي|رقم المعاملة|réf(?:érence)?|"
                     r"номер операции)\s*(?:no\.?|number|#|:)?\s*:?\s*((?=[A-Z\-]*\d)[A-Z0-9][A-Z0-9\-]{4,})", re.I)
# M-Pesa style: "QK12ABC345 Confirmed." / "... Imethibitishwa." - the code itself is the transaction id
_TXN_CODE = re.compile(r"\b((?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8,12})\s+(?:confirmed|imethibitishwa|"
                       r"thibitisha)", re.I)
_PHONE = re.compile(r"(?<!\d)\+?\d{9,13}(?!\d)")
_STATUS_ICON = re.compile(r"^(?:\d{1,3}%|[345]G\+?|4[6G]|LTE\+?|VoLTE|Vo|H\+?|E|R|\W{1,3}|\d{1,3})$", re.I)
# names of the wallets as they are written on receipts / SMS -> the method name of the table
_ALIASES = ((r"VF[\s\-]?Cash|فودافون\s*كاش|ڤودافون\s*كاش", "Vodafone Cash"), (r"تيجو\s*بيسا|TIGO\s?PESA", "Tigo Pesa (Yas)"),
            (r"M[\s\-]?PESA", "M-Pesa (Vodacom)"), (r"اورنج\s*كاش|أورنج\s*كاش|اورانج\s*كاش", "Orange Cash"),
            (r"اتصالات\s*كاش|e&\s*cash", "Etisalat Cash"), (r"انستا\s*باي|إنستاباي", "InstaPay"),
            (r"Moov\s+Money", "Moov Money"), (r"MTN\s+(?:Mobile\s+Money|MoMo)", "MTN"),
            (r"\bUSDT\b|\bTRC-?20\b|\bERC-?20\b|\bBEP-?20\b|\bBTC\b|\bETH\b|\bTxID\b|Trust Wallet|Binance|"
             r"\bcrypto\b", "Crypto"))


def _methods() -> list[str]:
    try:
        geo = json.loads(_DATA.read_text(encoding="utf-8"))["geo"]
    except (OSError, ValueError, KeyError):
        return []
    names = {m for g in geo.values() for m in g.get("deposit", [])}
    return sorted(names, key=len, reverse=True)


class OcrReader:
    def __init__(self, langs: str | None = None, timeout: float | None = None, binary: str = "tesseract"):
        self.langs = langs or os.environ.get("OCR_LANGS", "ara+eng+fra+rus")
        self.timeout = timeout or float(os.environ.get("OCR_TIMEOUT", "20"))
        self.binary = binary
        self.min_conf = float(os.environ.get("OCR_MIN_CONF", "50"))
        self.methods = _methods()

    @classmethod
    def available(cls) -> bool:
        return shutil.which("tesseract") is not None

    async def ocr(self, data: bytes) -> str | None:
        try:
            proc = await asyncio.create_subprocess_exec(
                self.binary, "stdin", "stdout", "-l", self.langs, "--psm", "6", "tsv",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(data), self.timeout)
        except (OSError, asyncio.TimeoutError) as exc:
            log.warning("ocr failed: %s", exc)
            return None
        if proc.returncode != 0:
            log.warning("ocr failed: %s", err.decode(errors="replace")[:200])
            return None
        return tsv_to_text(out.decode(errors="replace"), self.min_conf)

    async def read_image(self, data: bytes, mime: str) -> dict | None:
        text = await self.ocr(data)
        if text is None:
            return None
        info = parse_ocr(text, self.methods)
        if _weak(info):
            # retest 30.11 п.4: a photo of a screen taken by another phone (dark, noisy, small, dark mode, sent
            # sideways): more passes on a grey, contrasted, enlarged (inverted if dark) copy, and turned by 90° if the
            # picture lies on its side; the best reading wins
            for variant in await asyncio.to_thread(_variants, data):
                text2 = await self.ocr(variant)
                if text2:
                    info2 = parse_ocr(text2, self.methods)
                    if _rank(info2) > _rank(info):
                        text, info = text2, info2
                if not _weak(info):
                    break
        # stays in this process: MediaReader counts the personal data in it for /admin/stats and drops it
        info["_text"], info["_source"] = text, "ocr"
        return info


def _rank(info: dict) -> int:
    kind = info.get("kind")
    if kind in ("photo", "document") or info.get("summary") == "unreadable":
        return 0
    if kind == "other":
        return 1
    return 2 + sum(1 for k in ("method", "amount", "datetime", "status") if info.get(k))


def _weak(info: dict) -> bool:
    return _rank(info) <= 1 or (info.get("kind") == "payment_receipt" and not info.get("amount"))


def _enhance(data: bytes) -> bytes | None:
    out = _variants(data)
    return out[0] if out else None


def _variants(data: bytes) -> list[bytes]:
    """Copies for another OCR pass: enhanced (grey, enlarged, contrasted; inverted if it is a dark-mode screen),
    and if the picture lies on its side (landscape, like a phone screenshot sent sideways) the same turned by
    90° both ways. [] if Pillow cannot open it."""
    try:
        import io

        from PIL import Image, ImageFilter, ImageOps, ImageStat

        im = Image.open(io.BytesIO(data))
        im = ImageOps.exif_transpose(im).convert("L")
        if ImageStat.Stat(im).mean[0] < 110:  # dark mode: light text on black
            im = ImageOps.invert(im)
        if max(im.size) < 1800:
            k = 1800 / max(im.size)
            im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
        im = ImageOps.autocontrast(im.filter(ImageFilter.MedianFilter(3)), cutoff=2).filter(ImageFilter.SHARPEN)
        images = [im]
        if im.width > im.height * 1.15:
            images += [im.rotate(90, expand=True), im.rotate(-90, expand=True)]
        out = []
        for x in images:
            buf = io.BytesIO()
            x.save(buf, format="PNG")
            out.append(buf.getvalue())
        return out
    except Exception:  # noqa: BLE001 - no Pillow / a picture Pillow cannot open: keep the first reading
        return []


def tsv_to_text(tsv: str, min_conf: float = 60) -> str:
    """Tesseract TSV -> text of the words it is sure about, line by line. Plain text (no TSV header) is kept."""
    rows = tsv.splitlines()
    if not rows or not rows[0].startswith("level\t"):
        return tsv
    lines: dict[tuple, list[str]] = {}
    for row in rows[1:]:
        cols = row.split("\t")
        if len(cols) < 12 or not cols[11].strip():
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            continue
        if conf >= min_conf:
            lines.setdefault((cols[1], cols[2], cols[3], cols[4]), []).append(cols[11].strip())
    return "\n".join(" ".join(words) for words in lines.values())


_INDIC_RUN = re.compile(r"[٠-٩۰-۹][٠-٩۰-۹٫٬.,]*")
_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫٬", "01234567890123456789.,")


def _latin_digits(line: str) -> str:
    """Arabic-Indic digits -> 0-9. Tesseract gives a run of them in an Arabic line in visual order ("٠٠٠١" for
    1000), so such a run is turned back first."""
    return _INDIC_RUN.sub(lambda m: m.group(0)[::-1].translate(_INDIC), line)


def _clean_lines(text: str) -> list[str]:
    """OCR lines without bidi marks and without the phone status bar ("22:00 4G 87%") at the top.

    Retest 30.11 п.7: the clock of the phone is not the time of the payment."""
    lines = [re.sub(r"[ \t]+", " ", _latin_digits(_BIDI.sub("", ln))).strip() for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln]
    for i in range(min(2, len(lines))):
        m = re.search(_TIME, lines[i])
        rest = (lines[i][:m.start()] + " " + lines[i][m.end():]).split() if m else None
        if m and len(lines[i]) <= 30 and all(_STATUS_ICON.match(t) for t in rest):
            lines[i] = ""
    return [ln for ln in lines if ln]


def _find_methods(flat: str, methods: list[str]) -> list[str]:
    """Payment methods named on the picture, in the order of the table (longest name first), each once."""
    found: list[tuple[int, str]] = []
    rest = flat
    for pattern, name in _ALIASES:
        for m in re.finditer(pattern, rest, re.I):
            found.append((m.start(), name))
            rest = rest[:m.start()] + " " * (m.end() - m.start()) + rest[m.end():]
    for name in methods:
        base = name.split(" (")[0]
        for m in re.finditer(rf"(?<![^\W_]){re.escape(base)}(?![^\W_])", rest, re.I):
            found.append((m.start(), name))
            rest = rest[:m.start()] + " " * (m.end() - m.start()) + rest[m.end():]
    out: list[str] = []
    for _, name in sorted(found):
        if name not in out:
            out.append(name)
    return out


def _amount(lines: list[str]) -> str | None:
    """The amount of the operation: not the min / max hint of a form, a limit, the balance or the fee."""
    for ln in lines:
        if _NOT_AMOUNT_LINE.search(ln):
            continue
        if m := _AMOUNT.search(ln):
            return re.sub(r"\s+", " ", m.group(0)).strip()
    return None


def _datetime(lines: list[str]) -> str | None:
    """Date and time of the operation as written: a date with a time > a date (+ a time on its own line) > a time."""
    date_only = time_only = None
    for ln in lines:
        for m in [*_DATE_WORDS.finditer(ln), *_DATETIME.finditer(ln)]:
            value = m.group(0).strip(" ,")
            has_date = not _BARE_TIME.match(value)
            has_time = bool(re.search(_TIME, value))
            if has_date and has_time:
                return value
            if has_date and date_only is None and not re.fullmatch(r"\d{1,4}", value):
                date_only = value
            elif not has_date and time_only is None:
                time_only = value
    if date_only and time_only:
        return f"{date_only} {time_only}"
    return date_only or time_only


def _visible(lines: list[str], limit: int = 220) -> str:
    """The message as it is written on an error / AvaBet page, without long numbers (they may be personal data)."""
    keep = [ln for ln in lines if not re.fullmatch(r"(?i)ok|ок|حسنا|موافق|avabet|close|cancel|إغلاق|\W*", ln)]
    text = " / ".join(keep)
    text = re.sub(r"\d[\d \-]{5,}\d", lambda x: "****" + re.sub(r"\D", "", x.group(0))[-4:], text)
    return text[:limit]


def parse_ocr(text: str, methods: list[str] | None = None) -> dict:
    lines = _clean_lines(text)
    flat = " ".join(lines)
    if len(re.sub(r"\W", "", flat)) < 8:
        return {"kind": "other", "summary": "unreadable"}
    if _ID_DOC.search(flat):
        return {"kind": "id_document", "summary": "identity document"}
    for m in _DIGITS.finditer(flat):
        if luhn_ok(m.group(0)) and len(re.sub(r"\D", "", m.group(0))) >= 15 and not _RECEIPT.search(flat):
            return {"kind": "bank_card", "summary": "bank card"}
    named = _find_methods(flat, methods if methods is not None else _methods())
    method = named[0] if named else None
    amount = _amount(lines)
    status = ("failed" if _FAILED.search(flat) else "successful" if _SUCCESS.search(flat)
              else "pending" if _PENDING.search(flat) else None)
    when = _datetime(lines)
    sender = _SENDER.search(flat) or _SENDER_RTL.search(flat)
    txn = _TXN_ID.search(flat) or _TXN_CODE.search(flat)
    topic = "withdrawal" if _WITHDRAW.search(flat) else "deposit" if _DEPOSIT.search(flat) else None
    direction = "outgoing" if _OUTGOING.search("\n".join(lines)) else "incoming" if _INCOMING.search(flat) else None

    # Retest 30.11 п.2: a USSD window / an SMS draft is never a receipt, whatever amount is written on it
    if _USSD.search(flat):
        return {"kind": "ussd_window", "summary": "a USSD pop-up window of the wallet (typed code / menu), not a "
                "message from the wallet", "method": method}
    if _CHAT_APP.search(flat) and not (txn and amount and not _FIRST_PERSON_PAID.search(flat)):
        return {"kind": "chat_screenshot", "summary": "a screenshot of a chat (messenger): what people wrote "
                "there is not a receipt from the wallet", "method": method}
    if _SENT_BY_PLAYER.search(flat) and amount:
        return {"kind": "sms_draft", "summary": "an outgoing message sent BY the player himself (marked "
                "delivered / read), not a message from the wallet", "method": method}
    if _DRAFT.search(flat):
        return {"kind": "sms_draft", "summary": "a list of SMS where the payment text is marked as a draft: the "
                "player typed it himself, it is not a message from the wallet", "method": method}
    # "To: AvaBet deposit" on a wallet receipt is the recipient, not a page of the site
    wallet = bool(amount and (txn or direction or re.search(r"receipt|إيصال|reçu|recibo|квитанц|\bчек", flat, re.I)))
    form = bool(re.search(r"\bmin(?:imum)?\b|الحد الأدنى|الحد الادنى|минимум|минимальн", flat, re.I)
                and re.search(r"\bmax(?:imum)?\b|الحد الأقصى|الحد الاقصى|максимум|максимальн", flat, re.I))
    site = bool(_SITE.search(flat)) or (bool(_BRAND.search(flat)) and not wallet) or (form and not txn)
    error_line = next((ln for ln in lines if _SITE_ERROR.search(ln)), None)
    # п.3: an error / a rule on the AvaBet site or in the wallet: the message itself is the content
    if error_line and (site or not amount) and not (txn and amount):
        return {"kind": "error_screen", "summary": ("an error / notice on the AvaBet site" if site else
                                                    "an error message") + (f" ({topic})" if topic else ""),
                "method": method, "status": "failed" if _FAILED.search(error_line) else None,
                "error_text": _visible(lines), "page": topic}
    if site:
        if _REQUESTS.search(flat) and (status or amount):  # the list of requests in the AvaBet history
            return {"kind": "withdrawal_request" if topic != "deposit" else "avabet_page",
                    "summary": f"the list of {topic or 'withdrawal'} requests in the AvaBet history",
                    "method": method, "amount": amount, "datetime": when, "status": status, "page": topic}
        if len(named) >= 2 and not status:  # п.1: the page to choose a method, there is no request on it
            return {"kind": "avabet_page", "summary": f"the AvaBet page to choose a {topic or 'payment'} method "
                    f"(methods listed: {', '.join(named[:8])}); there is no request and no receipt on it",
                    "page": topic}
        if _FORM_HINT.search(flat) and status is None:  # п.1: the deposit form, the 50 EGP is the minimum hint
            return {"kind": "avabet_page", "summary": f"the AvaBet {topic or 'payment'} form (amount field, amount "
                    "buttons, minimum / maximum hint); nothing was paid or created on it yet", "method": method,
                    "page": topic}
        if topic == "withdrawal":
            return {"kind": "withdrawal_request", "summary": "a withdrawal request on the AvaBet site",
                    "method": method, "amount": amount, "datetime": when, "status": status, "page": topic}
        # п.2: the AvaBet deposit page ("Pending", the number for the transfer) is not a receipt from the wallet
        return {"kind": "avabet_page", "summary": f"a {topic or 'payment'} page / request on the AvaBet site "
                "itself, not a receipt or SMS from the wallet", "method": method, "amount": amount,
                "status": status, "page": topic}

    if status == "failed" and not amount:
        kind = "error_screen"
    elif _WITHDRAW.search(flat) and not direction:
        kind = "withdrawal_request"
    elif _RECEIPT.search(flat) or (amount and method) or (amount and (txn or _PHONE.search(flat))):
        # п.4: an SMS of the wallet is a receipt if it has the amount and a number or a transaction id
        kind = "payment_receipt"
    else:
        kind = "other"
    if kind == "other" and not (method or status):
        # no receipt words, no payment method, no status: whatever digits OCR found are noise, not an amount
        return {"kind": "photo", "summary": "no receipt, payment screen or error message: no payment text on it"}
    if kind == "payment_receipt" and status is None and amount and (txn or direction == "outgoing"):
        status = "successful"  # "تم تحويل 300 جنيه لرقم ..." / "Umetuma TSh 5,000": the SMS confirms a done transfer
    error = None
    if status == "failed":
        line = next((ln for ln in lines if _FAILED.search(ln)), "")
        error = re.sub(r"\d{5,}", lambda x: "****" + x.group(0)[-4:], line)[:120] or None
    summary = {"payment_receipt": "payment receipt", "withdrawal_request": "withdrawal request",
               "error_screen": "error screen", "other": "screenshot"}[kind]
    return {"kind": kind, "summary": summary + " (read by OCR)", "method": method, "amount": amount,
            "datetime": when, "status": status, "error_text": error,
            "sender_last4": re.sub(r"\D", "", sender.group(1))[-4:] if sender else None,
            "transaction_last4": re.sub(r"\W", "", txn.group(1))[-4:] if txn and kind == "payment_receipt" else None,
            # the full id stays on this server: only its hash is kept, to find the same receipt in another chat
            "_txn": txn.group(1) if txn and kind == "payment_receipt" else None,
            "direction": direction if kind == "payment_receipt" else None}
