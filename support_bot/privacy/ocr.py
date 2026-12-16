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

from . import rapid
from .redact import luhn_ok

log = logging.getLogger(__name__)

_DATA = Path(__file__).resolve().parents[1] / "data" / "payment_methods.json"
# Letter codes must stand alone: "Table 2" is not "LE 2" (a photo of a cupcake once became "amount: le 2")
_CURRENCY = (r"(?:(?<![^\W\d_])(?:EGP|LE|NGN|KES|KSh|TZS|TSh|ZMW|GHS|XOF|CFA|FCFA|CDF|ARS|USD|USDT|KGS|сом|ETB|ZAR|TRY|"
             r"AZN|SAR|JOD|جنيه|جنيها|جنيهات|ريال|دينار|دنانير|naira|pounds?|cedis?|shillings?|francs?|kwacha|фунт\w*)(?![^\W\d_])|"
             r"E£|GH₵|ج\.م|د\.أ|₦|\$|₺)")
# real files 16.12: a space inside a number only before a group of 3 digits ("25 000,00"), so "JOD 5.00 00" (the
# time under a notification), "3000.00 5" (TZS read as 5) and "JOD 0 42" do not become one number
_NUM = r"(?:\d{1,3}(?:[ \u00a0]\d{3})+(?:[.,]\d{1,3})?(?![\d.,])|\d[\d.,]{0,12}\d|\d)"
_AMOUNT = re.compile(rf"(?:{_CURRENCY}\s*(?:-\s*)?({_NUM}))|(?:({_NUM})\s*{_CURRENCY})|"
                     # KG: "-300,00 с" / "2 500,00 c" - the som sign (Cyrillic or Latin c) after a number with kopecks
                     r"(?:(?<![\d.,])(?<![\d.,] )(\d{1,3}(?:[ \u00a0]\d{3})+,\d{2}|\d{1,6},\d{2})\s?[сc©](?![^\W\d_]))", re.I)
_TIME = r"\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AaPp]\.?[Mm]\.?)?"
_DATETIME = re.compile(rf"\b\d{{1,4}}[./-]\d{{1,2}}[./-]\d{{1,4}}(?:[ ,T]+(?:at\s+)?{_TIME})?|\b{_TIME}(?![\d/.-])", re.I)
_MONTHS = (r"jan(?:uary|vier)?|feb(?:ruary)?|févr(?:ier)?|mar(?:ch|s)?|apr(?:il)?|avr(?:il)?|may|mai|june?|juin|"
           r"july?|juil(?:let)?|aug(?:ust)?|août|sept?(?:ember|embre)?|oct(?:ober|obre)?|nov(?:ember|embre)?|"
           r"dec(?:ember)?|déc(?:embre)?|"
           # es / pt: "2 de diciembre de 2026, 19:40 hs" (Mercado Pago, retest 2.12 п.6)
           r"ene(?:ro)?|febrero|marzo|abr(?:il)?|mayo|junio|julio|agosto|septiembre|octubre|noviembre|"
           r"dic(?:iembre)?|dez(?:embro)?|"
           # real files 16.12: "25 أكتوبر 2026" (Orange Cash EG, Zain Cash JO), "30 сент. 2026, 12:26" (Optima24 KG)
           r"يناير|فبراير|مارس|أبريل|ابريل|إبريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|أكتوير|اكتوير|نوفمبر|"
           r"ديسمبر|"
           r"янв\w*|фев\w*|мар\w*|апр\w*|ма[яй]|июн\w*|июл\w*|авг\w*|сен\w*|окт\w*|ноя\w*|дек\w*")
# "8 September 2026, 9:27 PM" / "Sep 8, 2026 9:27 PM"
_DATE_WORDS = re.compile(
    rf"\b(?:(?:{_MONTHS})(?![^\W\d_])\.?\s+\d{{4}}|\d{{1,2}}\s+(?:de\s+)?(?:{_MONTHS})(?![^\W\d_])\.?(?:,?\s+(?:de\s+)?\d{{4}})?|"
    rf"(?:{_MONTHS})(?![^\W\d_])\.?\s+\d{{1,2}}(?:,?\s+\d{{4}})?)"
    # retest 8.12 п.6: "21 de octubre de 2026 - 13:44" (Mercado Pago, a dash before the hour)
    rf"(?:,?\s+(?:at\s+|à\s+|-\s+|a las\s+)?{_TIME})?", re.I)
_BARE_TIME = re.compile(rf"^\s*{_TIME}\s*$", re.I)
_SUCCESS = re.compile(r"success|successful|completed|approved|done|confirmed|confirmé|ناجح|بنجاح|تمت|تم بنجاح|"
                      r"تم تحويل|تم ارسال|تم إرسال|umetuma|umelipa|imethibitishwa|réussi|effectué|exitos|успешно|"
                      r"выполнен|одобрен|оплачен|enviad[ao]|exitosa|aprobad[ao]", re.I)
_FAILED = re.compile(r"fail|declined|rejected|error|insufficient|cancel|فشل|مرفوض|خطأ|رصيد غير كاف|échou|refus|error|"
                     r"ошибк|отклон|تعذر|could not be|impossible de|не удалось", re.I)
_PENDING = re.compile(r"pending|processing|in progress|under review|قيد|جار|تحت المراجعة|en cours|en attente|"
                      r"pendiente|в обработке|ожида|на проверке|на рассмотрении", re.I)
_RECEIPT = re.compile(r"receipt|transfer|transaction|reference|ref\.?|sent|إيصال|تحويل|عملية|رقم مرجعي|reçu|transfert|"
                      # retest 11.12: a bank SMS (Arab Bank JO: "4.850JOD ... من حساب ... إلى"), a TID of Airtel
                      r"من حساب|تم خصم|خصم مبلغ|\bdebited\b|\bcredited\b|\bTID\b|"
                      r"recibo|чек|перевод|квитанц|umetuma|umepokea|kumbukumbu|muamala|comprobante|transferencia|"
                      r"operaci[oó]n|comprovante", re.I)
_WITHDRAW = re.compile(r"withdraw|payout|سحب|retrait|retiro|retirada|retirando|вывод|выплат", re.I)
_DEPOSIT = re.compile(r"deposit|top ?up|إيداع|ايداع|شحن|dépôt|recharge|depósito|депозит|пополн", re.I)
# real screens 07.12: a bank statement PDF (with the passport line in its header) is not an identity document
_STATEMENT = re.compile(r"card statement|bank statement|account statement|statement of account|выписка|"
                        r"relev[ée] de compte|كشف حساب|كشف الحساب", re.I)
_ID_DOC = re.compile(r"passport|national id|identity card|date of birth|بطاقة الرقم القومي|جواز سفر|تاريخ الميلاد|passeport|carte d.identit|pasaporte|паспорт|дата рождения", re.I)
_SENDER = re.compile(r"(?:from|sender|من|المرسل|de la part|expéditeur|от|отправитель|wallet(?: number)?|wallet no\.?|"
                     r"رقم المحفظة|номер кошелька|"
                     # retest 2.12 п.6: the wallet in a Word / PDF file under other labels
                     r"sender(?:'s)? (?:number|phone|account)|(?:phone|mobile|msisdn|wallet)(?: number| no\.?)?|"
                     r"payer|num[ée]ro(?: de (?:t[ée]l[ée]phone|portefeuille|compte))?|t[ée]l[ée]phone|"
                     r"رقم الهاتف|رقم الموبايل|رقم المرسل|محفظة|телефон|кошел[её]к)\s*:?\s*\+?([\d \-]{7,20}\d)", re.I)
# Tesseract gives an Arabic line right to left: "01001982785 من:" - the number comes before the label
_SENDER_RTL = re.compile(r"\+?(\d[\d \-]{6,19}\d)\s*(?:من|المرسل)\s*:")
_DIGITS = re.compile(r"\d[\d \-]{11,22}\d")
_BIDI = re.compile("[‎‏‪-‮⁦-⁩؜]")

# Retest 30.11: what is NOT a receipt although it has a method, an amount or a status on it
# п.2: the pop-up of a USSD code (operators do not accept it), a draft SMS typed by the player himself
_USSD_CANCEL = r"(?:cancel|إلغاء|الغاء|إلغا|annuler|отмена|ghairi)"
_USSD_SEND = r"(?:send|إرسال|ارسال|reply|رد|envoyer|отправ\w*|tuma)"
_USSD = re.compile(r"\bUSSD\b|(?<![\w*#])\*\d{1,4}(?:\*\d*)*#|"
                   # retest 2.12 п.3: in an Arabic line Tesseract gives "*9#" right to left: "#9*" / "*#9"
                   r"(?<![\w*#])#\d{1,4}\*(?![\w*#])|(?<![\w*#])\*#\d{1,4}(?![\w*#])|"
                   # real screens 07.12: the fourth order "9#*", and the text of the VF-Cash pop-up itself
                   # ("... اطلب *9# و اشحن  مزيد:0"), whose buttons OCR often loses (dark theme)
                   r"(?<![\w*#])\d{1,4}#\*(?![\w*#])|\bاطلب\s*[*#]{0,2}\d{1,4}[*#]{1,2}\s*و\b|"
                   r"(?<![\d.])0\s*:\s*مزيد|مزيد\s*:\s*0(?![\d.])|"
                   r"(?:ادخل|أدخل|إدخل)\s+(?:الرقم السري|الرمز السري|رقمك السري)|"
                   r"enter (?:your |the )?(?:pin|secret code|mpin)|entrez (?:votre |le )?code|введите pin|"
                   rf"{_USSD_CANCEL}\b.{{0,40}}\b(?:{_USSD_SEND[3:-1]}|ok)\b|"
                   # the buttons of the pop-up in the other order: "إرسال  إلغاء" (Send left, Cancel right)
                   rf"\b{_USSD_SEND}\s{{0,40}}{_USSD_CANCEL}\s*$", re.I | re.M)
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
                   # retest 11.12, 292 real files of the testers: pages of the site the rules did not know
                   # the bottom menu of the app (EN / FR / AR)
                   r"popular\s+favou?rites|populaire\s+favoris|favoris\s+coupon|bet\s+slip\s+history|"
                   r"رائج\s+المفضلة|المفضلة\s+القسيمة|القسيمة\s+التاريخ|"
                   # messages of the site about a deposit / a withdrawal ("via epayment", "rejected by operator")
                   r"via\s+e-?payment|par\s+paiement\s+[ée]lectronique|عبر\s+الد[فق]ع\s+الإلكتروني|"
                   r"rejected\s+by\s+(?:the\s+)?operator|rejet[ée]\s+par\s+l.op[ée]rateur|من\s+قبل\s+العامل|"
                   # payment inquiries (the player's appeals about a payment) and their fields
                   r"demandes?\s+de\s+paiement|demandes?\s+sur\s+les\s+paiements|demande\s+n°|"
                   r"num[ée]ro\s+de\s+la\s+demande|votre\s+identifiant\s+de\s+joueur|informations\s+de\s+paiement|"
                   r"num[ée]ro\s+de\s+transfert\s+unique|обращени[ея]\s+№|номер\s+обращения|ваш\s+id\s+игрока|"
                   r"реквизиты\s+агента|уникальный\s+номер\s+перевода|استفسارات\s+الدفع|payment\s+inquir|"
                   r"your\s+player\s+id|unique\s+transfer\s+number|"
                   # the unpaid top-up request in English ("You have an outstanding request to top up")
                   r"outstanding\s+request|account\s+deposits|amount\s+to\s+pay|"
                   # real files 16.12: the unpaid top-up in Arabic, "the request is created", the history in RU / FR
                   r"طلب\s+شحن\s+حساب\s+غير\s+مدفوع|المبلغ\s+لدفع|تم\s+إنشاء\s+الطلب|تم\s+انشاء\s+الطلب|"
                   r"история\s+операций|управление\s+сч[её]том|платежные\s+обращения|historique\s+des\s+transactions|"
                   r"query\s+no\.|query\s+number|date\s+and\s+time\s+of\s+query|payment\s+queries|"
                   r"if\s+you\s+have\s+not\s+made\s+a\s+transfer|transfer\s+the\s+exact\s+amount|"
                   # the withdrawal pages and the requests in ES / AR / RU (a cut screenshot without the title)
                   r"retirando\s+de\s+la\s+cuenta|solicitudes?\s+de\s+retir|fecha\s+de\s+solicitud|"
                   r"el\s+pago\s+es\s+posible|tipos\s+de\s+sistemas\s+de\s+pago|renovar\s+estado|"
                   r"payout\s+available\s+from|date\s+of\s+request|выплата\s+возможна|дата\s+запроса|"
                   r"способ\s+выплаты|تاريخ\s+تقديم\s+الطلب|الدفع\s+ممكن\s+مع|سحب\s+الأموال|سحب\s+الاموال|"
                   r"سجل\s+المعاملات|إدارة\s+الحساب|ادارة\s+الحساب|"
                   # a bet: details / history of the bets
                   r"d[ée]tails?\s+du\s+pari|nombre\s+d.[ée]v[ée]nements|gains\s+potentiels|coupon\s+de\s+pari|"
                   r"معلومات\s+الرهان|الرهان\s*:|stake\s*\(|winnings\s*\(|\baccumulator\b|"
                   # the amount form of a deposit with the bonus ("أدخل المبلغ" + "مكافأة")
                   r"(?:أدخل|ادخل)\s+المبلغ.{0,40}مكاف|"
                   r"choose (?:a |the )?(?:deposit |withdrawal |payment )?method|select (?:a |the )?(?:deposit |"
                   r"withdrawal |payment )?method|withdraw funds|deposit funds|my (?:withdrawal|deposit)s?|"
                   r"(?:withdrawal|deposit) (?:requests?|history)|اختر طريقة|طلبات السحب|سجل السحب|"
                   r"choisissez (?:une |la )?méthode|méthode de retrait|выберите (?:способ|метод)|заявки на вывод|"
                   # retest 2.12 п.1: the cashier pages of the site in FR / EN / AR / RU (CI page without the logo)
                   r"retirer des fonds|retrait du compte|demandes? de retrait|types? de syst[eè]mes? de paiement|"
                   r"portefeuilles? [ée]lectroniques?|paiements? mobiles?|confirme[zr] (?:les )?transactions|"
                   r"d[ée]p[oô]ts? du compte|payment system types?|types? of payment systems?|"
                   r"confirm (?:the )?transactions via|e-?wallets|withdrawal from (?:the )?account|"
                   r"أنواع أنظمة الدفع|انواع انظمة الدفع|إيداعات الحساب|ايداعات الحساب|سحب من الحساب|"
                   r"المحافظ الإلكترونية|المحافظ الالكترونية|أكد المعاملات|"
                   r"типы платежных систем|электронные кошельки|вывод со счета|пополнение счета|"
                   # real screens 07.12: the deposit form of avabetegypt.com in the browser (no cashier title)
                   r"قم بتحويل الأموال في غضون|قم بتحويل الاموال في غضون|قبل إنشاء طلب|قبل انشاء طلب|"
                   r"اكتب رقمك الذ[يى]|قم بتحميل (?:ال)?سكرين|السكرين شوت|make the transfer within|"
                   r"upload (?:a |the )?screenshot of", re.I)
_FORM_HINT = re.compile(r"\bmin(?:imum)?\b|\bmax(?:imum)?\b|الحد الأدنى|الحد الادنى|الحد الأقصى|الحد الاقصى|"
                        r"الأدنى|الادنى|الأقصى|الاقصى|"
                        r"минимум|максимум|минимальн|максимальн|enter (?:the )?amount|أدخل المبلغ|ادخل المبلغ|"
                        r"введите сумму|montant minimum|montant maximum", re.I)
# a line whose amount is not the amount of the operation: a hint, a limit, the balance, a fee, an advert
_NOT_AMOUNT_LINE = re.compile(rf"{_FORM_HINT.pattern}|limit|lim[ií]te|balance|\bbal\s+is\b|solde|salio|رصيد|баланс|остаток|"
                              r"\bfee\b|\bfees\b|charges?\b|frais|رسوم|مصاريف|مصروفات|عمولة|комисс|\bada\b|"
                              # retest 2.12 п.1: the advert under the Orange Cash SMS ("وفر 540 جنيه" = save 540)
                              r"\boffer\b|\bsave\b|discount|\bpromo|cashback|\bbonus|وفر|خصم|عرض|اشتراك|"
                              r"économisez|réduction|скидк|акци", re.I)
# "Amount: 1000.00" / "بمبلغ 1000.00" (the currency on the next line) / "Итого 500,00 с": the number after the word
# is the amount even without a currency code next to it
_AMOUNT_WORD = re.compile(r"(?:\bamount\b|\btotal\b|\bsum\b|\bmontant\b|\bmonto\b|\bimporte\b|\bkiasi\b|"
                          r"\bjumla\b|\bсумма\b|\bитого\b|\bpayment of\b|المبلغ الإجمالي|المبلغ الاجمالي|المبلغ|بمبلغ|بملغ|مبلغ|قيمة|قيمه|تم تحويل)\s*(?:paid|payé|pagado|"
                          r"оплаты|платежа|المدفوع)?\s*[:：]?\s*(?:(?:{c})\s*)?(?:[a-zA-Z]{{0,2}}\.(?=-))?(?:-\s*)?({n})(?:\s*({c}|с|сом)"
                          r"(?![^\W\d_]))?".format(c=_CURRENCY[3:-1], n=_NUM), re.I)
_AMOUNT_WORD_RTL = re.compile(r"(?:({c})\s*)?-?\s?({n})\s*({c})?\s*(?:المبلغ الإجمالي|المبلغ الاجمالي|المبلغ)\W*$"
                             .format(c=_CURRENCY[3:-1], n=_NUM), re.I)
_AMOUNT_LABEL = re.compile(r"итогов\w* сумм\w*|сумма (?:платежа|перевода|оплаты)|المبلغ\s+\S+\s+المحول|"
                           r"المبلغ الإجمالي|المبلغ الاجمالي|total amount|amount paid|montant total|monto total|"
                           r"\bamount\b|\bmontant\b|\bmonto\b|المبلغ|"
                           # retest 11.12: Airtel Money ZM "Payment of ZMW" / "100.00 Till Number" on the next line
                           r"\bpayment of\b", re.I)
_UPLOAD_HINT = re.compile(r"لعملية التحويل الناجح\w*|للتحويل الناجح|التحويل الناجح\w*|of (?:the |a )?successful "
                          r"(?:transfer|payment)|du (?:transfert|paiement) r[ée]ussi|успешного (?:перевода|платежа)",
                          re.I)
_REGISTERED = re.compile(r"registration (?:is )?(?:completed|complete|successful|done)|successfully registered|"
                         r"account (?:has been |was )?created|تم التسجيل|التسجيل بنجاح|تم إنشاء الحساب|تم انشاء الحساب|"
                         r"inscription (?:réussie|terminée)|compte (?:a été )?créé|регистрация (?:завершена|прошла)|"
                         r"вы (?:успешно )?зарегистрированы|usajili umekamilika", re.I)
_SITE_ERROR = re.compile(r"limit\w*\s+(?:is\s+)?(?:exceed|reach)|exceed\w*|reached\b.{0,30}limit|not allowed|"
                         r"try again|réessayer|intente de nuevo|попробуйте (?:снова|позже|еще)|حاول مرة|حاول مره|"
                         r"حاول لاحق|"
                         r"only\b.{0,60}\bsame\b|same (?:payment )?method|unable to|invalid|denied|"
                         r"فشل|تجاوز|غير مسموح|غير متاح|نفس الطريقة|نفس طريقة|الحد اليومي|"
                         r"превышен|лимит|только тем же|недоступ|dépassé|limite atteinte|même méthode|"
                         r"insufficient|declined|rejected|error|erreur|ошибк|отклон|refus|échou|"
                         # retest 2.12 п.4: the daily limit, the rule of the same method, a request not created
                         r"daily (?:withdrawal |deposit )?limit|(?:withdrawal|deposit) limit|"
                         r"only (?:be )?possible|(?:could|can)\s?not|couldn.t|can.t be|failed to|"
                         r"حد السحب|حد الإيداع|حد الايداع|الحد اليومي|لقد وصلت إلى حد|لقد وصلت الى حد|تعذر|لا يمكن|"
                         r"يرجى المحاولة|المحاولة مرة|فقط بنفس|بنفس الطريقة|نفس التفاصيل|طريقة الدفع نفسها|"
                         r"limite (?:quotidienne|journali[eè]re)|impossible de|seulement (?:avec|par)|"
                         r"не удалось|невозможно|дневной лимит|"
                         # real screens 07.12: the errors of the site as OCR gives them (a word of it often lost)
                         r"السحب اليوم[يى]|حاول تقديم طلب|حدث خطأ|خطأ ما|حدث خطا|(?:أثناء|اثناء) (?:إرسال|ارسال) الطلب|"
                         r"(?:بإعادة|إعادة|اعادة) المحاولة|فشل التفويض|مستخدم بالفعل|already (?:been )?used|"
                         r"d[ée]j[aà] utilis[ée]|уже использ|something went wrong", re.I)
_REQUESTS = re.compile(r"(?:withdrawal|deposit) (?:requests|history)|my (?:withdrawal|deposit)s|طلبات السحب|"
                       r"سجل السحب|заявки на вывод|история вывод|"
                       # retest 11.12: a request without the title of the list (ES / EN / RU / AR) and the history
                       r"solicitudes? de retir|fecha de solicitud|payout available from|date of request|"
                       r"выплата возможна|дата запроса|تاريخ تقديم الطلب|الدفع ممكن مع|سجل المعاملات", re.I)
# real files 16.12: pages of the site that only list things (no request is made on them): the payment inquiries
# (the player's appeals to the payment team), the history of operations, the notifications of the site
_INQUIRY = re.compile(r"استفسارات الدفع|الاستفسار رقم|رقم الاستفسار|تاريخ وزمن الاستفسار|payment quer|payment inquir|"
                      r"query no\.|query number|date and time of query|demandes? de paiement|demandes? sur les paiements|"
                      r"demande n°|num[ée]ro de la demande|обращени[ея] №|номер обращения", re.I)
_HISTORY = re.compile(r"история операций|historique des transactions|transaction history|سجل المعاملات", re.I)
_NOTICES = re.compile(r"\(\s*(?:rejected|successf?ull?|rejet[ée]|r[ée]ussi|رفض|نجاح)\s*!?\s*\)\s*!?", re.I)
_UNPAID = re.compile(r"طلب\s+شحن\s+حساب\s+غير\s+مدفوع|outstanding\s+request\s+to\s+top\s+up|المبلغ\s+لدفع|"
                     r"لدفع\s*:|إعادة\s+تعبئة\s+الحساب|اعادة\s+تعبئة\s+الحساب|"
                     r"amount\s+to\s+pay", re.I)
# the button "something went wrong? tell us" under a successful CliQ transfer is not a failure
_REPORT_BUTTON = re.compile(r"حدث\s+خطأ\s+ما\s*[؟?]?\s*يرجى\s+إبلاغنا|something\s+wrong\s*\?|report\s+(?:an\s+)?issue",
                            re.I)
_OP_DATE_LINE = re.compile(r"transaction|المعاملة|операци|(?:^\W*(?:date|تاريخ|дата)\b|\sتاريخ\W*$)(?!.*(?:query|"
                           r"demande|الاستفسار|обращ|request))", re.I)
# the cashier of the site lists the methods as logos under headings; on a withdrawal page they are what may be chosen,
# not the method of the request on it (that one is on the "payment method" line, "Electronic" on most GEOs)
_METHOD_SECTIONS = re.compile(r"recommended|recommand[ée]s|e-?wallets|mobile payments|payment cards|paiements mobiles|"
                              r"portefeuilles [ée]lectroniques|cryptomonnaie|cryptocurrenc|рекомендованные|"
                              r"электронные кошельки|банковские карты|криптовалют|موصى به|التحويل البنكي|عملة الكريبتو|"
                              r"المحافظ الإلكترونية|bank transfer", re.I)
_METHOD_LINE = re.compile(r"payment method|способ выплаты|طريقة الدفع|mode de paiement|m[ée]todo de pago|method\b", re.I)


def _page_method(lines: list[str], named: list[str], methods: list[str]) -> str | None:
    """The method of a request on a page of the site: from its own line, never from the logos of the cashier."""
    for ln in lines:
        if _METHOD_LINE.search(ln):
            found = _find_methods(ln, methods)
            if found:
                return found[0]
    if _METHOD_SECTIONS.search(" ".join(lines)) or len(named) >= 2:
        return None
    return named[0] if named else None


_BET = re.compile(r"d[ée]tails?\s+du\s+pari|nombre\s+d.[ée]v[ée]nements|gains\s+potentiels|coupon\s+de\s+pari|"
                  r"معلومات\s+الرهان|الرهان\s*:|stake\s*\(|winnings\s*\(|\baccumulator\b|"
                  r"\bcote\s*:|\bmise\s*:|الحالة\s*:?\s*\W*\s*(?:خسارة|خاسر|مقبول|استرداد)", re.I)
_OUTGOING = re.compile(r"تم تحويل|تم ارسال|تم إرسال|قمت بتحويل|حولت|\bsent to\b|transferred to|you (?:have )?sent|"
                       r"transfer to|paid to|umetuma|umelipa|imetumwa|imelipwa|vous avez envoy[ée]|\bpayment of\b|"
                       r"successfully\s+transferred|أرسلت|ارسلت|transfert .{0,20}vers|переведено|"
                       r"отправлено|^\s*to\s*:|^\s*إلى\s*:|^\s*الى\s*:", re.I | re.M)
_INCOMING = re.compile(r"received from|you (?:have )?received|umepokea|imepokelewa|تم استلام|استلمت|استقبلت|تم إضافة|umepokea|"
                       r"vous avez reçu|получено|зачислено|поступил", re.I)
# retest 11.12: Airtel Money ZM / CD "TID: MP260929.1752.D36258." - the whole id with its dots (the first part
# alone is only the date and would make two payments of one day "the same receipt")
_TID = re.compile(r"\bTID\s*:?\s*((?=[A-Z.]*\d)[A-Z0-9]{4,}(?:\.[A-Z0-9]{2,}){1,4})", re.I)
_TXN_ID = re.compile(r"(?:ref(?:erence)?|transaction(?: id)?|trans(?:action)? id|txn(?: id)?|trx(?: id)?|"
                     r"kumbukumbu(?: no\.?)?|رقم العملية|رقم مرجعي|رقم المعاملة|رقم الحركة|الرقم المرجعي|réf(?:érence)?|"
                     r"номер операции|n[uú]mero de operaci[oó]n|c[oó]digo de (?:identificaci[oó]n|operaci[oó]n)|"
                     r"id de (?:la )?transacci[oó]n)\s*(?:no\.?|number|#|:)?\s*:?\s*((?=[A-Z\-]*\d)[A-Z0-9][A-Z0-9\-]{4,})",
                     re.I)
# M-Pesa style: "QK12ABC345 Confirmed." / "... Imethibitishwa." - the code itself is the transaction id
_TXN_CODE = re.compile(r"\b((?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8,12})\s+(?:confirmed|imethibitishwa|"
                       r"thibitisha)", re.I)
_PHONE = re.compile(r"(?<!\d)\+?\d{9,13}(?!\d)")
_STATUS_ICON = re.compile(r"^(?:\d{1,3}%|[345]G\+?|4[6G]|LTE\+?|VoLTE|Vo|H\+?|E|R|\W{1,3}|\d{1,3})$", re.I)
# names of the wallets as they are written on receipts / SMS -> the method name of the table
_ALIASES = ((r"VF[\s\-]?Cash|فودافون\s*كاش|ڤودافون\s*كاش", "Vodafone Cash"), (r"تيجو\s*بيسا|TIGO\s?PESA", "Tigo Pesa (Yas)"),
            (r"M[\s\-]?PESA", "M-Pesa (Vodacom)"), (r"اورنج\s*كاش|أورنج\s*كاش|اورانج\s*كاش|Orange\s?Cash", "Orange Cash"),
            (r"اتصالات\s*كاش|e&\s*(?:cash|money)|\bet\s?money|etisalat\s*money", "Etisalat Cash"),
            (r"خدمة\s*كليك|\bكليك\b", "CliQ"), (r"انستا\s*باي|إنستاباي", "InstaPay"),
            (r"Moov\s+Money", "Moov Money"),
            # retest 8.12 п.6: the names as they stand on real receipts (one word, the logo read as letters)
            (r"Mercado\s?Pago", "Mercado Pago"), (r"\bO[!1lI]?\s?Pay\b", "OPay"),
            (r"(?<![^\W\d_])[OО0][!1lI|]?\s?(?:Деньги|Dengi)|\(OF\s+Деньги", "O!Dengi"),
            (r"(?<![!\w])[MМmм]\s?(?:bank|банк)\b|«Мбанк»", "MBank"), (r"MTN\s+(?:Mobile\s+Money|MoMo)", "MTN"),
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

    async def ocr(self, data: bytes, attempts: int = 2, psm: int = 6, langs: str | None = None) -> str | None:
        """Retest 2.12 п.2: 4 chats with files at once gave "the file is broken". Tesseract processes now wait in a
        queue (OCR_CONCURRENCY at once, one CPU thread each), the timeout counts only the run itself, a process that
        timed out is killed (it used to keep the CPU busy), and a failed run is tried once more."""
        for attempt in range(attempts):
            async with _slots():
                proc = None
                try:
                    proc = await asyncio.create_subprocess_exec(
                        self.binary, "stdin", "stdout", "-l", langs or self.langs, "--psm", str(psm), "tsv",
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                        env={**os.environ, "OMP_THREAD_LIMIT": os.environ.get("OMP_THREAD_LIMIT", "1")})
                    out, err = await asyncio.wait_for(proc.communicate(data), self.timeout)
                except (OSError, asyncio.TimeoutError) as exc:
                    log.warning("ocr failed (attempt %d): %r", attempt + 1, exc)
                    if proc is not None and proc.returncode is None:
                        try:
                            proc.kill()
                            await proc.wait()
                        except ProcessLookupError:
                            pass
                    continue
            if proc.returncode != 0:
                log.warning("ocr failed: %s", err.decode(errors="replace")[:200])
                continue
            return tsv_to_text(out.decode(errors="replace"), self.min_conf)
        return None

    async def read_image(self, data: bytes, mime: str) -> dict | None:
        text = await self.ocr(data)
        if text is None:
            return None
        info = parse_ocr(text, self.methods)
        first = {k: info.get(k) for k in ("amount", "datetime")}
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
        if info.get("kind") in ("payment_receipt", "withdrawal_request") and not info.get("amount"):
            # real screens 07.12: the big amount at the top of a receipt ("50 EGP", "-5.000F", "$ 150.000,00") is
            # lost by the block mode; the automatic page layout reads such headings
            # retest 11.12 п.6: with "ara" the big "-2.000F" of a Wave receipt (CI) is read as "3"; a model of a script
            # that is not on the screen at all only adds noise to the Latin heading
            drop = {"rus"} if not re.search("[а-яА-Я]{3}", text) else set()
            if not re.search("[\u0600-\u06ff]{3}", text):
                drop.add("ara")
            text2 = await self.ocr(data, psm=3, langs="+".join(x for x in self.langs.split("+") if x not in drop)
                                   or None if drop else None)
            info2 = parse_ocr(text2, self.methods) if text2 else {}
            if text2 and not info2.get("amount") and info2.get("kind") == info.get("kind"):
                info2["amount"] = _heading_amount(_clean_lines(text2))
            if info2.get("amount") and info2.get("kind") == info.get("kind"):
                for key in ("amount", "datetime", "status", "method"):
                    if not info.get(key) and info2.get(key):
                        info[key] = info2[key]
                text = text + "\n" + text2
        if info.get("kind") == "payment_receipt" and not info.get("method"):
            # retest 2.12 п.6: the wallet name is often white text on a coloured header ("Vodafone Cash" on red),
            # which the plain pass loses; read it from a copy where such bands are turned into dark text on white
            banner = await asyncio.to_thread(_banner_variant, data)
            text2 = await self.ocr(banner) if banner else None
            if not (text2 and _find_methods(" ".join(_clean_lines(text2)), self.methods)):
                variants = await asyncio.to_thread(_variants, data)  # dark mode: the inverted copy
                text2 = await self.ocr(variants[0]) if variants else None
            if text2:
                named = _find_methods(" ".join(_clean_lines(text2)), self.methods)
                if named:
                    info["method"] = named[0]
                    text = text + "\n" + text2
        if info.get("kind") in ("payment_receipt", "withdrawal_request") and not (
                info.get("datetime") and info.get("method") and info.get("status")):
            # retest 8.12 п.6: the date in grey on a dark receipt (Mercado Pago), the status badge of a request
            binary = await asyncio.to_thread(_binary_variant, data)
            text2 = await self.ocr(binary) if binary else None
            info2 = parse_ocr(text2, self.methods) if text2 else {}
            if info2.get("kind") == info.get("kind"):
                for key in ("datetime", "method", "status", "amount"):
                    if not info.get(key) and info2.get(key):
                        info[key] = info2[key]
                text = text + "\n" + text2
        # real files 16.12: a second engine (PaddleOCR models on the CPU) for what Tesseract lost: the big
        # "-5.000F" of Wave, "-4 900 FCFA", the date of a small PDF receipt. The Latin model reads numbers best; on an
        # Arabic or Cyrillic screen the model of that script runs after it for what is still missing. The Arabic model
        # loses and turns numbers around ("900" -> "006"), so an amount from it counts only if another pass saw it too
        script_ = rapid.script_of(text)
        passes = [("latin", 1)] + ([(script_, 1)] if script_ != "latin" else []) + \
            ([("arabic", 2)] if script_ == "arabic" else [])
        engine_texts = ""
        for script, scale in passes:
            kind = info.get("kind")
            tiny = _tiny_amount(info.get("amount"))
            if not ((kind in ("payment_receipt", "withdrawal_request")
                     and not (info.get("amount") and info.get("datetime") and not tiny) or kind in ("photo", "other"))
                    and rapid.available()):
                break
            text2 = await rapid.read_text(data, self.timeout, script, scale)
            info2 = parse_ocr(text2, self.methods) if text2 else {}
            if script == "latin":
                engine_texts += "\n" + (text2 or "")
            if script == "arabic" and info2.get("amount"):
                amount2 = str(info2["amount"]).translate(_INDIC)
                digits = re.sub(r"\D", "", amount2)
                # "400.00 جنيه" with its decimals and currency is read whole; a bare "006" may be turned around
                if len(digits) < 2 or digits[0] == "0" or not (
                        digits in re.sub(r"\D", "", (text + engine_texts).translate(_INDIC))
                        or re.fullmatch(r"[1-9]\d{0,5}[.,]\d{2,3}\s*[^\d\s]\S*", amount2)):
                    info2.pop("amount")
            if info2.get("kind") in ("payment_receipt", "withdrawal_request", "error_screen", "avabet_page") \
                    and kind in ("photo", "other") and _rank(info2) > _rank(info) + 1:
                info = info2 | {k: v for k, v in info.items() if k == "method" and v and not info2.get("method")}
                text = text + "\n" + text2
            elif info2.get("kind") == kind or (info2.get("kind") in ("payment_receipt", "other") and
                                                kind == "payment_receipt"):
                for key in ("amount", "datetime", "status"):
                    if not info.get(key) and info2.get(key):
                        info[key] = info2[key]
                if info.get("amount") and info2.get("amount") and _lost_point(info["amount"], info2["amount"]):
                    info["amount"] = info2["amount"]  # "25000 ج.م" for "250.00": Tesseract lost the point
                if tiny and info2.get("amount") and not _tiny_amount(info2["amount"]):
                    # "5" for "200 EGP" (InstaPay): one digit left of a big heading; the other engine read it whole
                    info["amount"] = info2["amount"]
                text = text + "\n" + text2
        # 16.12: what only an extra pass found (a heading, a contrasted copy, the second engine), or a screen with
        # several SMS, is a guess: the bot shows it to the player and asks «is that right?» before it goes to the card
        unsure = [k for k in ("amount", "datetime") if info.get(k) and (info.get(k) != first.get(k) or info.get("several")
                                                                    or k == "amount" and _tiny_amount(info[k]))]
        if unsure and info.get("kind") in ("payment_receipt", "withdrawal_request"):
            info["unsure"] = ",".join(unsure)
        # stays in this process: MediaReader counts the personal data in it for /admin/stats and drops it
        info["_text"], info["_source"] = text, "ocr"
        return info


_SLOTS: dict[int, asyncio.Semaphore] = {}


def _slots() -> asyncio.Semaphore:
    """One queue of Tesseract runs per event loop (the tests make a new loop for each test)."""
    loop = asyncio.get_running_loop()
    sem = _SLOTS.get(id(loop))
    if sem is None:
        n = int(os.environ.get("OCR_CONCURRENCY", "0")) or max(2, os.cpu_count() or 2)
        sem = _SLOTS[id(loop)] = asyncio.Semaphore(n)
    return sem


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
        im = src = ImageOps.exif_transpose(im).convert("L")
        if ImageStat.Stat(im).mean[0] < 110:  # dark mode: light text on black
            im = ImageOps.invert(im)
        if max(im.size) < 1800:
            k = 1800 / max(im.size)
            im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
        im = ImageOps.autocontrast(im.filter(ImageFilter.MedianFilter(3)), cutoff=2).filter(ImageFilter.SHARPEN)
        images = [im]
        if im.width > im.height * 1.15:
            images += [im.rotate(90, expand=True), im.rotate(-90, expand=True)]
        if max(src.size) >= 1200:
            # real screens 07.12: a short message in big letters on a large screenshot ("فشل التفويض") is read
            # only at half the size
            images.append(src.resize((src.width // 2, src.height // 2), Image.BICUBIC))
        out = []
        for x in images:
            buf = io.BytesIO()
            x.save(buf, format="PNG")
            out.append(buf.getvalue())
        return out
    except Exception:
        return []


def _binary_variant(data: bytes) -> bytes | None:
    """Retest 8.12 п.6: grey text close to the background ("21 de octubre de 2026 - 13:44" in dark grey on black on
    a Mercado Pago receipt) is lost by the passes above. Every pixel that differs from the main background by a
    little is made black, the rest white. None if Pillow cannot open the picture."""
    try:
        import io

        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("L")
        hist = im.histogram()
        bg = max(range(256), key=lambda v: hist[v])
        if bg < 128:
            out = im.point(lambda v: 0 if v > bg + 22 else 255)
        else:
            out = im.point(lambda v: 0 if v < bg - 45 else 255)
        if max(out.size) < 1600:
            k = 1600 / max(out.size)
            out = out.resize((int(out.width * k), int(out.height * k)), Image.NEAREST)
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def _banner_variant(data: bytes) -> bytes | None:
    """Rows that are mostly a saturated colour (a red / green header, a coloured button) -> light pixels there become
    black text on white; the rest of the picture stays as it is (grey). None if there is no such band / no Pillow."""
    try:
        import io

        from PIL import Image, ImageOps

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if max(im.size) < 1400:
            k = 1400 / max(im.size)
            im = im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)
        hsv = im.convert("HSV")
        sat = hsv.getchannel("S").point(lambda v: 255 if v > 90 else 0)
        val = hsv.getchannel("V")
        grey = im.convert("L")
        w, h = im.size
        sat_px, val_px, out_px = sat.load(), val.load(), grey.load()
        found = False
        for y in range(h):
            row = sum(1 for x in range(0, w, 4) if sat_px[x, y])
            if row * 4 < w * 0.35:
                continue
            found = True
            for x in range(w):
                # the background of the band -> white; light unsaturated pixels (the text) -> black
                out_px[x, y] = 0 if (not sat_px[x, y] and val_px[x, y] > 150) else 255
        if not found:
            return None
        buf = io.BytesIO()
        grey.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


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


# the line under every SMS of a wallet in Google Messages ("the sender does not accept replies"): not an error
_FOOTER = re.compile(r"قبول الردود|التواصل معه مباشر|مزيد من المعلومات|can.t reply to this|doesn.t (?:accept|support) "
                     r"replies|ne peut pas recevoir de r[ée]ponse|нельзя ответить|не принимает ответы|"
                     r"لا يمكن الرد على هذا الرمز", re.I)
# real screens 07.12: what Tesseract makes of some signs, fixed only where a number stands next to them
_OCR_FIXES = (
    (re.compile(r"(?<=\d)\$(?=[.,]?\d)"), "5"),  # "Tsh3$,000" (a handwriting font): "$" inside a number is a 5
    (re.compile(r"(?<![\w$])S\s?(?=\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?(?!\d))"), "$ "),  # "S 150.000,00"
    (re.compile(r"(?<![\w.,])(\d{1,3}(?:[.,]\d{3})*)F\b"), r"\1 FCFA"),  # Wave CI: "-5.000F" (not "79GB0930F")
    (re.compile(r"(?<=\d)\s?مجع(?![^\W\d_])|(?<![^\W\d_])مجع\s?(?=\d)"), " EGP "),  # InstaPay: orange "EGP"
    # "٤٩ جنيه" in a PDF: the Arabic-Indic 4 is read as the letter "ع", the run comes in visual order ("9ع")
    (re.compile(r"(?<![\w])(?=[0-9عغ]*\d)(?=[0-9عغ]*[عغ])[0-9عغ]{2,6}(?=\s*(?:جنيه|ج\.م))"),
     lambda m: m.group(0)[::-1].replace("ع", "4").replace("غ", "4")),
    (re.compile(r"(?<![\w£])£(?=\d{1,5}\s*(?:جنيه|ج\.م))"), "4"),  # the same "٤" read as "£": "£9 جنيه" = 49
    (re.compile(r"(?<![^\W\d_])[5S][еe][рp](?![^\W\d_])(?=\.?\s+\d)"), "Sep"),  # "5ер 2026" (rus in OCR_LANGS)
    # OPay: "Sep 12th, 2026 14:22:31" - the ordinal of the day hides the year from the date rules
    (re.compile(rf"\b((?:{_MONTHS})(?![^\W\d_])\.?\s+\d{{1,2}})(?:st|nd|rd|th)\b", re.I), r"\1"),
    # retest 11.12 (Mercado Pago / Personal Pay): "21 де octubre" - rus in OCR_LANGS reads the Spanish "de" in Cyrillic
    (re.compile(r"(?<=\d\s)де(?=\s+[a-zA-Z])"), "de"),
    (re.compile(r"\b2MW(?=\s?\d)"), "ZMW"),  # Airtel Money ZM: "Payment of 2MW 30.00"
    (re.compile(r"(?<=\d)(\.?\s+)а(?=\s+las\b)"), r"\1a"),  # "1/septiembre/2026 а las 14:17" (Cyrillic а)
    # real files 16.12: "جنيه" in the bold font of the Orange Cash app is read as "au>" / "ax" next to the number
    (re.compile(r"(?<![^\W\d_])au>(?=\s*\d)"), "جنيه"), (re.compile(r"(?<=\d)\s?(?:au>|ax)(?![^\W\d_])"), " جنيه"),
    (re.compile(r"(?<=\d\d\s)[РP][МM](?![^\W\d_])"), "PM"), (re.compile(r"(?<=\d\d\s)[АA][МM](?![^\W\d_])"), "AM"),
)


def _fix_ocr(line: str) -> str:
    for pattern, repl in _OCR_FIXES:
        line = pattern.sub(repl, line)
    return line


def _clean_lines(text: str) -> list[str]:
    """OCR lines without bidi marks and without the phone status bar ("22:00 4G 87%") at the top.

    Retest 30.11 п.7: the clock of the phone is not the time of the payment."""
    lines = [re.sub(r"[ \t]+", " ", _fix_ocr(_latin_digits(_BIDI.sub("", ln)))).strip()
             for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln and not _FOOTER.search(ln)]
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


# real files 16.12: the balance / the fee is a number right after its word, often in the middle of a line or on the
# next line ("Kiasi Tsh10,000. Salio" / "jipya ni Tsh 25,386.", "Airtel Money bal is" / "ZMW 42.98. TID",
# "تكلفة المعاملة 2.00 جنيهات"): that number is blanked out before the amount is looked for
_NOT_AMOUNT_NUMBER = re.compile(
    r"(?:\bsalio(?:\s+(?:lako|lake|jipya|la|ya|M-?Pesa|Tigo\s?Pesa|ni|is))*|\bbal(?:ance)?(?:\s+is)?|"
    r"(?:nouveau\s+|new\s+|available\s+)?(?:solde|balance)(?:\s+(?:est|is|disponible))?|"
    r"(?:ال)?رصيد[\u0600-\u06ff ]{0,30}?(?:هو)?|баланс|остаток|"
    r"\bfees?\b|\bfrais\b|\bcommission\b|комисси\w*|\bada\b|\bmakato(?:\s+\w+)?|\bVAT\b|cashback used|"
    r"رسوم[\u0600-\u06ff ]{0,15}|مصاريف[\u0600-\u06ff ]{0,15}|تكلفة[\u0600-\u06ff ]{0,15}|عمولة|"
    # adverts of the wallets: "Cashout with EGP 5 & transfer with EGP 1", "بدل 840 جنيه", "ب 160 جنيه بدل 225"
    r"\b(?:cash\s?out|transfer)\s+with|\bwith\s+(?=EGP)|بدل|لما تدفع)"
    rf"[\s.:،,]*(?:{_CURRENCY}\s*)?-?{_NUM}(?:\s*{_CURRENCY})?"
    # Dinarak: "الرصيد الحالي: .4" / ". JOD5.000" - a digit of the balance split off by OCR, the rest below
    rf"(?:[ .]*\n[ .]*{_CURRENCY}\s*{_NUM}(?=[ .]*(?:\n|$)))?|"
    # "EGP 5 & transfer with EGP 1" (the advert cut at the top), the balance of the account in the AvaBet header
    rf"{_CURRENCY}\s*{_NUM}(?=\s*&\s*transfer)|(?:{_CURRENCY}\s*)?{_NUM}(?:\s*{_CURRENCY})?(?=[^\n\d]{{0,8}}AVA\s?BET)|"
    rf"(?<=AVABET)[^\n\d]{{0,8}}(?:{_CURRENCY}\s*)?{_NUM}(?:\s*{_CURRENCY})?(?![\d.,])|"
    # a right-to-left line: "JOD 35.493 رصيدك المتاح", "300.81 رصيدك الحالي فى اورنج كاش"
    rf"(?:{_CURRENCY}\s*)?{_NUM}(?:\s*{_CURRENCY})?[ \t.:،,]{{0,3}}(?=(?:ال)?رصيد)", re.I)


def _mask_not_amounts(lines: list[str]) -> list[str]:
    text = "\n".join(lines)

    def blank(m: re.Match) -> str:
        if re.search(r"insufficient|غير كا|insuffisant|недостаточно|haitoshi", text[max(0, m.start() - 25):m.start()],
                     re.I):
            return m.group(0)
        return re.sub(r"[^\n]", " ", m.group(0))
    return _NOT_AMOUNT_NUMBER.sub(blank, text).split("\n")


def _amount(lines: list[str]) -> str | None:
    """The amount of the operation: not the min / max hint of a form, a limit, the balance, the fee or an advert.

    Retest 2.12 п.1: the number after "Amount" / "بمبلغ" / "Итого" wins (the currency may be on the next line or
    be a sign Tesseract does not know, "500,00 с"); a 0 is never the amount ("مصاريف الخدمة 0 جنيه" is the fee)."""
    lines = _mask_not_amounts(lines)
    for i, ln in enumerate(lines[:-1]):
        # real files 16.12: "عملية تحويل أموال ناجحة بمبلغ" / "300.00 لرقم 0103..." (Orange Cash SMS)
        if re.search(r"(?:بمبلغ|مبلغ|amount of|\bkiasi)\W*$", ln, re.I) and not _NOT_AMOUNT_LINE.search(ln) \
                and not re.search(r"\d{2}", ln):  # "JOD 50.00 استلام المبلغ" (RTL): the amount is on this line
            m = re.match(rf"\W*(?:({_CURRENCY[3:-1]})\s*)?({_NUM})\s*({_CURRENCY[3:-1]})?(?![\d])", lines[i + 1], re.I)
            if m and not _zero(m.group(2)) and not _id_number(m.group(2)):
                cur = m.group(1) or m.group(3)
                return m.group(2) + (f" {cur}" if cur else "")
            # "تم تحويل مبلغ" / "جم الىرقم 200.00" (e& money, the currency and "to" before the number)
            m = re.search(r"(?<![\d.,])([1-9]\d{0,5}[.,]\d{2})(?![\d.,])", lines[i + 1])
            if m and re.search(r"ج\.?م|جنيه|EGP|الى|إلى", lines[i + 1]) and not re.search(r"\d", ln):
                return m.group(1)
    for i, ln in enumerate(lines):
        if _NOT_AMOUNT_LINE.search(ln.split(":")[0] if ":" in ln[:25] else ln[:25]) or _balance_below(lines, i):
            continue
        for m in _AMOUNT_WORD.finditer(ln):
            number = m.group(1).strip()
            if _zero(number) or _id_number(number) or (
                    re.fullmatch(r"\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?", number) and not m.group(2)
                    and (m.group(0).startswith("تم تحويل") or re.search(r"[./-]\d+[./-]", number)
                         or not re.search(r"المبلغ|amount|montant|monto|сумма|kiasi", m.group(0), re.I))):
                # "12.10" after "تم تحويل" can be a date; "60.00 ج.م" with its currency is the amount
                continue
            cur = m.group(2)
            if not cur and i + 1 < len(lines):  # "...بمبلغ 1000.00" / "جنيه لرقم ...": the currency below
                nxt = re.match(rf"\s*({_CURRENCY})", lines[i + 1], re.I)
                cur = nxt.group(1) if nxt else None
            if not cur and m.group(0).startswith("تم تحويل"):
                continue  # "تم تحويل 9& الي": a number after the verb is an amount only with its currency
            if cur == "с":
                cur = "сом"
            before = _cur_before(m)
            return (before + number + ("" if before or not cur else f" {cur}")).strip()
    for ln in lines:
        # real files 16.12: an Arabic line read right to left: "-20.16 المبلغ الإجمالي" (Zain Cash, "د.أ" lost)
        m = _AMOUNT_WORD_RTL.search(ln)
        if m and not _zero(m.group(2)):
            cur = m.group(1) or m.group(3)
            return (m.group(2) + (f" {cur}" if cur else "")).strip()
    for i, ln in enumerate(lines):
        # real screens 07.12: "Итоговая сумма" / "المبلغ الإجمالي المحول" alone on a line, the number above / below
        if _AMOUNT_LABEL.search(ln) and not re.search(r"\d", ln):
            for j in (i + 1, i - 1):
                if 0 <= j < len(lines) and not _NOT_AMOUNT_LINE.search(lines[j]):
                    m = re.match(r"\s*(?:-\s*)?((?:" + _CURRENCY[3:-1] + r")\s*)?(\d{1,3}(?:[ .,]\d{3})*(?:[.,]\d{1,2})?)"
                                 r"(?!\d)\s*(" + _CURRENCY[3:-1] + r"|с|сом)?(?![^\W\d_])", lines[j], re.I)
                    if m and not _zero(m.group(2)) and (m.group(1) or m.group(3) or len(lines[j]) <= 24):
                        cur = "сом" if m.group(3) == "с" else m.group(3)
                        if not (cur or m.group(1)) and (c := re.search(_CURRENCY, ln, re.I)):
                            cur = c.group(0)  # "Payment of ZMW" / "100.00": the currency on the label line
                        return ((m.group(1) or "") + m.group(2) + (f" {cur}" if cur else "")).strip()
    for i, ln in enumerate(lines):
        if _NOT_AMOUNT_LINE.search(ln) or _balance_below(lines, i):
            continue
        for m in _AMOUNT.finditer(ln):
            number = m.group(1) or m.group(2) or m.group(3) or "0"
            if not _zero(number) and not _id_number(number):
                return re.sub(r"\s+", " ", m.group(0)).strip()
    # real files 16.12 (Orange Money JO PDF): the labels are lost, "5.000 / 0.000 / 5.000" stay - the amount and the
    # total are the same number, the fee is 0
    alone = [m.group(1) for ln in lines if (m := re.fullmatch(r"\W*(\d{1,6}[.,]\d{2,3})\W*", ln)) and not _zero(m.group(1))]
    twice = [x for x in dict.fromkeys(alone) if alone.count(x) >= 2]
    if len(twice) == 1:
        return twice[0]
    return None


# retest 11.12 п.1: "رصيد حسابك فى فودافون كاش" / "الحالي 401.51": the balance label and its number on two lines
_BALANCE_HEAD = re.compile(r"رصيد|balance|solde|salio|баланс|остаток", re.I)
_BALANCE_TAIL = re.compile(r"الحالي|الحالى|المتاح|current|actuel|disponible|текущ", re.I)


def _balance_below(lines: list[str], i: int) -> bool:
    """The line continues the balance of the line above ("رصيد حسابك ..." / "الحالي 401.51"): not the amount."""
    ln = lines[i]
    if _BALANCE_TAIL.search(ln) and not _AMOUNT_WORD.search(ln.replace("الحالي", "")):
        return True
    if re.search(r"amount|total|montant|monto|kiasi|المبلغ|بمبلغ|сумм|итого", ln, re.I):
        return False  # "Insufficient balance" / "Amount: 1000 EGP": the amount has its own label
    return i > 0 and bool(_BALANCE_HEAD.search(lines[i - 1])) and not re.search(r"\d", lines[i - 1]) \
        and not re.search(r"insufficient|غير كا|insuffisant|недостаточно|haitoshi", lines[i - 1], re.I) \
        and bool(re.fullmatch(r"\W*[^\W\d_]{0,12}\W*\d[\d.,\s]*\W*(?:" + _CURRENCY[3:-1] + r")?\W*", ln, re.I))


# retest 11.12 п.1: several SMS of the wallet on one screenshot, each with "تاريخ العملية <time> <date>"
_OP_TIME = re.compile(r"(?:تاريخ|تابيخ|تاريح|ت[اأ]ريخ)?\s*العم[لا]ي[ةه]\s*:?\s*(\d{1,2}:\d{2})"
                      r"(?:\s+(\d{1,2}-\d{1,2}-\d{2,4}))?")
# the number the money went TO is the recipient, never the player's wallet
_RECIPIENT = re.compile(r"(?:لرقم|إلى رقم|الى رقم|الي رقم|\bto(?: number| account| wallet)?\s*:?|\bkwa\b[^\d\n]{0,40}|"
                        r"\brecipient(?: number| account)?\s*:?|destinataire\s*:?|получател\w*\s*:?)\s*\+?"
                        r"(\d(?:[\d\-]|\s(?=\d{3}))*\d)", re.I)


_SENDER_HEAD = re.compile(r"\bsender(?:'s)?\b|\bfrom account\b|\bdebit(?:ed)? account\b|\bpayer\b|بيانات المرسل|"
                          r"\bexp[ée]diteur\b|отправител", re.I)
_OTHER_HEAD = re.compile(r"\brecipient\b|\bbeneficiary\b|\breceiver\b|\bto account\b|destinataire|получател|"
                         r"المستلم|المستفيد", re.I)
_WALLET_NO = re.compile(r"(?<![\d.:/])(\+?\d[\d \-]{1,6}(?:\*{2,}|[\d \-]{3,10})[\d \-]{0,6}\d)(?![\d.:/])")


def _sender_block(lines: list[str]) -> str | None:
    """Retest 11.12 п.6: an OPay receipt in Word: "Sender Details" in one cell, the name and "OPay | 810 *** 4567" in
    the next lines. The last 4 digits of the first wallet number after the sender label, before any recipient label."""
    for i, ln in enumerate(lines):
        if not _SENDER_HEAD.search(ln):
            continue
        tail = _SENDER_HEAD.split(ln, maxsplit=1)[-1]
        for chunk in [tail, *lines[i + 1:i + 4]]:
            if chunk is not tail and (_OTHER_HEAD.search(chunk) or _SENDER_HEAD.search(chunk)):
                break
            m = _WALLET_NO.search(chunk)
            if m and len(re.sub(r"\D", "", m.group(1))) >= 4 and not _DATETIME.search(chunk):
                return re.sub(r"\D", "", m.group(1))[-4:]
    return None


def _operations(lines: list[str]) -> list[tuple[str, str | None]]:
    """(time, date) of every "date of the operation" line, top to bottom (an SMS list: the latest is the last)."""
    out = []
    for ln in lines:
        for m in _OP_TIME.finditer(_swap_time(ln)):
            date = m.group(2) if m.group(2) and re.fullmatch(r"\d{2}-\d{2}-\d{2,4}", m.group(2)) else None
            if date is None:
                d2 = re.search(r"\b\d{2}-\d{2}-\d{2,4}\b", ln)
                date = d2.group(0) if d2 else None
            out.append((m.group(1), date))
    return out


def _last_operation(ops: list[tuple[str, str | None]]) -> str | None:
    """Several SMS: the time of the last one; its date if read, else the date of the SMS above when the hour is
    later the same day (the list is in order)."""
    time, date = ops[-1]
    if date:
        return f"{date} {time}"
    prev = next(((t, dd) for t, dd in reversed(ops[:-1]) if dd), None)
    if prev and prev[0] <= time.zfill(5):
        return f"{prev[1]} {time}"
    return time


def _heading_amount(lines: list[str]) -> str | None:
    """Real screens 07.12: the big amount of a receipt alone on a line near the top ("50" of InstaPay, whose orange
    "EGP" OCR drops). Only used for the second, page-layout pass of a receipt that has no amount."""
    for ln in lines[:6]:
        # "-2.000F": one digit before the thousands dot is enough (two digits at least in all)
        m = re.fullmatch(rf"-?\s?((?=\d[\d .,]*\d)\d{{1,3}}(?:[ .,]\d{{3}})*(?:[.,]\d{{2}})?)\s*({_CURRENCY[3:-1]})?",
                         ln, re.I)
        if m and not _zero(m.group(1)):
            return ln.lstrip("- ")
    return None


def _cur_before(m: re.Match) -> str:
    """"Amount: EGP 3,000" -> "EGP " (the currency written before the number)."""
    head = m.group(0)[:m.start(1) - m.start()]
    c = re.search(rf"({_CURRENCY})\s*$", head, re.I)
    return f"{c.group(1)} " if c else ""


def _id_number(number: str) -> bool:
    """A phone number / an id read next to a currency ("01282406917 جنيه, لرقم"), never an amount."""
    return bool(re.fullmatch(r"\d{9,}|0\d+", number.strip()))  # "006": a misread, never an amount


def _zero(number: str) -> bool:
    return not re.search(r"[1-9]", number)


def _datetime(lines: list[str]) -> str | None:
    """Date and time of the operation as written: a date with a time > a date (+ a time on its own line) > a time.

    Retest 2.12 п.7: a time without a date in the first two lines is the clock of the phone (the status bar merged
    with the title of the page: "22:27 Retirer des fonds 4G 79%"), never the time of the operation."""
    date_only = time_only = None
    for n, ln in enumerate(_norm_dates(ln) for ln in lines):
        for m in [*_DATE_WORDS.finditer(ln), *_DATETIME.finditer(ln)]:
            value = _swap_time(m.group(0).strip(" ,"))
            has_date = not _BARE_TIME.match(value)
            has_time = bool(re.search(_TIME, value))
            if has_date and has_time:
                return value
            if has_date and date_only is None and not re.fullmatch(r"\d{1,4}", value):
                date_only = value
            elif not has_date and time_only is None and n >= 2:
                time_only = value
    if date_only and time_only:
        return f"{date_only} {time_only}"
    return date_only or time_only


_REFRESH_TIMER = re.compile(r"(?:refresh status|update status|actualiser l.?[ée]tat|обновить статусы|تحديث الحالات)"
                            r"\W{0,3}\d{1,2}:\d{2}|\d{1,2}:\d{2}\W{0,3}تحديث الحالات", re.I)
_D = r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"


def _pm(m: re.Match, t: str = "t", ap: str = "ap") -> str:
    """"(09:52 م)" = 21:52, "(01:33 ص)" = 01:33."""
    h, mm = m.group(t).split(":")
    if (m.group(ap) or "") in ("م", "PM", "pm") and int(h) < 12:
        h = str(int(h) + 12)
    elif (m.group(ap) or "") in ("ص", "AM", "am") and int(h) == 12:
        h = "00"
    return f"{h}:{mm}"


_HAS_DATE = re.compile(r"\d{1,2}\s*[./-]\s*\d{1,2}|20\d\d|[A-Za-z\u0600-\u06ff\u0400-\u04ff]{3}")
_REF_DATE = re.compile(r"OJM\W{0,3}PAY\W{0,3}(20[2-3]\d)(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])([01]\d|2[0-3])([0-5]\d)([0-5]\d)?",
                       re.I)


def _lost_point(a, b) -> bool:
    """The same digits, but only b has the decimal point: "25000" / "250.00"."""
    da, db = (re.sub(r"\D", "", str(x).translate(_INDIC)) for x in (a, b))
    num_a = re.search(r"\d[\d.,]*", str(a).translate(_INDIC))
    return da == db and len(da) >= 4 and bool(re.search(r"[.,]\d{2}(?!\d)", str(b))) \
        and not (num_a and re.search(r"[.,]", num_a.group(0)))


def _tiny_amount(amount) -> bool:
    """One digit: what is left of a big amount heading Tesseract broke ("5" for "200 EGP")."""
    return bool(amount) and len(re.sub(r"\D", "", str(amount).translate(_INDIC))) < 2


def _date_from_reference(text: str, when: str | None) -> str | None:
    flat = re.sub(r"(?<=\d)[\s\u200e\u200f\u202a-\u202e]+(?=\d)", "", re.sub(r"[\u200e\u200f\u202a-\u202e]", "", text))
    m = _REF_DATE.search(flat)
    if not m:
        return None
    y, mo, d, h, mi, sec = m.groups()
    return f"{d}/{mo}/{y} {h}:{mi}" + (f":{sec}" if sec else "")


def _norm_dates(ln: str) -> str:
    """Real files 16.12: the ways a date and its time are written on AvaBet pages and receipts, brought to
    "<date> <time>": "26.10.2026 (15:48)" / "(15:48) 26.10.2026" / "15/10/2026 )00:58(" (the requests and the
    notifications), "(01:33 ص) 22.10.2026", "21:54 / 22/10/2026" and "22/10/2026 / 21:54" (payment inquiries),
    "01/09/2026 | 8:03 PM" (Axis), "24/10/2026 الساعة 06:24:46" (Orange Money JO), "1/septiembre/2026"
    (Mercado Pago), "Oct 2026, 01:52 AM 29" (the day put at the end of a right-to-left line). The timer of the
    "refresh status" button is not a time of anything."""
    ln = _REFRESH_TIMER.sub(" ", ln)
    # the notifications: "(م 02:14)" read right to left comes as "(> 02:14)", "(ص 12:56)" as "(so 12:56)"
    ln = re.sub(r"\(\s*>\s*(?=\d{1,2}:\d{2}\s*\))", "(م ", ln)
    ln = re.sub(r"\(\s*so\s+(?=\d{1,2}:\d{2}\s*\))", "(ص ", ln)
    tm = r"(?P<t>\d{1,2}:\d{2})(?::\d{2})?\s*(?P<ap>[صم]|AM|PM)?"
    ln = re.sub(rf"(?:[()]\s*)?(?:(?:(?P<ap0>[صم])|[^\w\s()]{{1,2}})\s*[()]?\s*)?{tm}\s*[^\w()]{{0,3}}[()]\s*(?P<d>{_D})",
                lambda m: f"{m.group('d')} {_pm(m, ap='ap0' if m.group('ap0') else 'ap')}", ln)
    ln = re.sub(rf"(?P<d>{_D})\s*[()]\s*{tm}\s*[()]", lambda m: f"{m.group('d')} {_pm(m)}", ln)
    ln = re.sub(rf"(?P<t>\d{{1,2}}:\d{{2}})\s*/\s*(?P<d>{_D})", r"\g<d> \g<t>", ln)
    ln = re.sub(rf"(?P<d>{_D})\s*(?:/|\||الساعة|الساعه)\s*(?P<t>\d{{1,2}}:\d{{2}})", r"\g<d> \g<t>", ln)
    ln = re.sub(r"\b(\d{1,2})\s*([/-])\s*([^\W\d_]{3,10})\s*\2\s*(\d{4})\b", r"\1 \3 \4", ln)  # 10-Oct-2026
    ln = re.sub(rf"^(.*?)\b((?:{_MONTHS})\.?\s+\d{{4}},?\s+{_TIME})\W*\s(\d{{1,2}})\W*$", r"\1\3 \2", ln, flags=re.I)
    return ln


def _swap_time(value: str) -> str:
    """Real screens 07.12: in an Arabic SMS Tesseract gives "02:57" as "57:02"; an hour over 23 is turned back."""
    def fix(m: re.Match) -> str:
        h, mm = int(m.group(1)), int(m.group(2))
        return f"{m.group(2)}:{m.group(1)}" if h > 23 and mm <= 23 else m.group(0)
    return re.sub(r"(?<![\d:])(\d{2}):(\d{2})(?![\d:])", fix, value)


def _visible(lines: list[str], limit: int = 220) -> str:
    """The message as it is written on an error / AvaBet page, without long numbers (they may be personal data)."""
    keep = [ln for ln in lines if not re.fullmatch(r"(?i)ok|ок|حسنا|موافق|avabet|close|cancel|إغلاق|\W*", ln)]
    text = " / ".join(keep)
    text = re.sub(r"\d[\d \-]{5,}\d", lambda x: "****" + re.sub(r"\D", "", x.group(0))[-4:], text)
    return text[:limit]


_DATE_LINE = re.compile(r"^\W*\d{1,4}[./-]\d{1,2}[./-]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?\W*$")


def _error_text(lines: list[str], error_line: str) -> str:
    """Retest 8.12 п.4: the message of the error from its own line on, not the top of the page.

    On the history of CI the refusal "Impossible de retirer ... (Demande de documents. Veuillez contacter notre
    équipe de sécurité.)" is the 9th line: the first 220 characters were the browser bar and the account header,
    and the reason of the refusal never reached the model. The message runs until the date under it."""
    start = next((i for i, ln in enumerate(lines) if error_line in ln), None)
    if start is None:  # the sentence goes over two lines: the line where it starts
        start = next((i for i, ln in enumerate(lines) if len(ln) > 12 and error_line.startswith(ln[:12])), None)
    if start is None:
        return _visible(lines)
    keep = []
    for ln in lines[start:start + 6]:
        if keep and _DATE_LINE.match(ln):
            break
        keep.append(ln)
    return _visible(keep, limit=300)


_ADVERT = re.compile(r"enjoy a better life.*|get free transfers.*|download (?:the )?app.*|"
                     # real files 16.12: "تواصل معانا على الواتساب" in the advert under an Orange Cash SMS
                     r"(?:تواصل|تتواصل) معانا[^.]{0,40}الواتساب|عن طريق الواتساب|\S*[./]\S*whatsapp\S*", re.I)
_DIAL_HINT = re.compile(r"\bcall\b|\bdial\b|check (?:your )?balance|balance inquiry|composez|للاستعلام|اتصل|наберите",
                        re.I)
_USSD_BUTTONS = re.compile(rf"\b{_USSD_CANCEL}\b|\b{_USSD_SEND}\b", re.I)


def _sms_with_code(flat: str, amount: str | None, txn: re.Match | None) -> bool:
    """Retest 11.12, real files: an SMS of the wallet that mentions a code ("call *777*4# for the balance", "Dial
    *115# to check balance") or "Online Payment with USSD push" on the details of a transaction is a receipt, not
    the USSD pop-up. Only with an amount and a transaction id / a dial hint, and never with the Send / Cancel
    buttons of the pop-up."""
    if not amount or _USSD_BUTTONS.search(flat):
        return False
    return bool(txn) or bool(_DIAL_HINT.search(flat) and _OUTGOING.search(flat))


def parse_ocr(text: str, methods: list[str] | None = None) -> dict:
    lines = _clean_lines(text)
    flat = " ".join(lines)
    if len(re.sub(r"\W", "", flat)) < 8:
        return {"kind": "other", "summary": "unreadable"}
    statement = bool(_STATEMENT.search(flat))
    if statement and re.search(r"no (?:transactions|operations)|нет операций|операций нет|aucune op[ée]ration|"
                               r"لا توجد (?:عمليات|معاملات)", flat, re.I):
        return {"kind": "document", "summary": "a bank statement without operations: not a receipt", "final": True}
    if _ID_DOC.search(flat) and not statement:
        return {"kind": "id_document", "summary": "identity document"}
    for m in _DIGITS.finditer(flat):
        if luhn_ok(m.group(0)) and len(re.sub(r"\D", "", m.group(0))) >= 15 and not _RECEIPT.search(flat):
            return {"kind": "bank_card", "summary": "bank card"}
    mlist = methods if methods is not None else _methods()
    named = _find_methods(flat, mlist)
    method = named[0] if named else None
    amount = _amount(lines)
    if amount and amount.startswith("$") and (re.search(r"جنيه|ج\.م|\bEGP\b", flat) or
                                              re.fullmatch(r"\$\s?\d{1,2}", amount)) \
            and not re.search(r"\bUSDT?\b|دولار|dollar", flat, re.I):
        amount = None  # real screens 07.12: "$26" is noise of a phone screen photographed at an angle (EGP SMS)
    said = _REPORT_BUTTON.sub(" ", _UPLOAD_HINT.sub(" ", flat))  # "upload the screenshot of the successful transfer" is not a status
    status = ("failed" if _FAILED.search(said) else "successful" if _SUCCESS.search(said)
              else "pending" if _PENDING.search(said) else None)
    when = _datetime(lines)
    ops = _operations(lines)
    several = len({t for t, _ in ops}) >= 2
    if several:  # retest 11.12 п.1: the time of the LAST SMS (the transfer), not of the first one (the balance)
        when = _last_operation(ops)
    recipient = _RECIPIENT.search(flat)
    sender = _SENDER.search(flat) or _SENDER_RTL.search(flat)
    if sender and recipient and re.sub(r"\D", "", sender.group(1))[-4:] == re.sub(r"\D", "", recipient.group(1))[-4:]:
        sender = None  # "لرقم 0115..." is the recipient: never the wallet of the player
    sender_last4 = re.sub(r"\D", "", sender.group(1))[-4:] if sender else _sender_block(lines)
    txn = _TID.search(flat) or _TXN_ID.search(flat) or _TXN_CODE.search(flat)
    plain = _ADVERT.sub(" ", flat)  # "Get free transfers, withdrawals ..." under an OPay receipt is not a withdrawal
    topic = "withdrawal" if _WITHDRAW.search(plain) else "deposit" if _DEPOSIT.search(plain) else None
    direction = "outgoing" if _OUTGOING.search("\n".join(lines)) else "incoming" if _INCOMING.search(flat) else None

    # Retest 30.11 п.2: a USSD window / an SMS draft is never a receipt, whatever amount is written on it
    if _DRAFT.search(flat):
        return {"kind": "sms_draft", "summary": "a list of SMS where the payment text is marked as a draft: the "
                "player typed it himself, it is not a message from the wallet", "method": method}
    if _USSD.search(flat) and not _sms_with_code(flat, amount, txn):
        return {"kind": "ussd_window", "summary": "a USSD pop-up window of the wallet (typed code / menu), not a "
                "message from the wallet", "method": method}
    site_words = bool(_SITE.search(flat))  # "write to us on Telegram" on the deposit page is not a chat
    if _CHAT_APP.search(plain) and not site_words and not (txn and amount and not _FIRST_PERSON_PAID.search(flat)):
        return {"kind": "chat_screenshot", "summary": "a screenshot of a chat (messenger): what people wrote "
                "there is not a receipt from the wallet", "method": method}
    if _SENT_BY_PLAYER.search(flat) and amount:
        return {"kind": "sms_draft", "summary": "an outgoing message sent BY the player himself (marked "
                "delivered / read), not a message from the wallet", "method": method}
    # "To: AvaBet deposit" on a wallet receipt is the recipient, not a page of the site
    form = bool(re.search(r"\bmin(?:imum)?\b|الحد الأدنى|الحد الادنى|минимум|минимальн", flat, re.I)
                and re.search(r"\bmax(?:imum)?\b|الحد الأقصى|الحد الاقصى|максимум|максимальн", flat, re.I))
    receipt_word = re.search(r"receipt|إيصال|reçu|recibo|квитанц|\bчек|comprobante|comprovante|итого", flat, re.I)
    # "Получатель AVABET" on an MBank receipt is the recipient, not a page of the site (even if the sum is not read)
    wallet = bool(amount and (txn or direction or receipt_word)) or bool(method and receipt_word and not form)
    site = site_words or (bool(_BRAND.search(flat)) and not wallet) or (form and not txn)
    error_line = next((ln for ln in lines if _SITE_ERROR.search(ln)), None)
    if error_line is None and (m := _SITE_ERROR.search(flat)):
        error_line = m.group(0)  # retest 2.12 п.4: the sentence of the rule goes over two lines
    if site and _BET.search(flat):  # retest 11.12: the details / history of a bet, nothing about a payment
        return {"kind": "avabet_page", "summary": "a bet (bet details / bet history) on the AvaBet site: it is "
                "not a payment, a receipt or a request; the stake and the winnings are not a deposit or a withdrawal",
                "page": "bet"}
    if site and (_INQUIRY.search(flat) or (_HISTORY.search(flat) and not error_line) or _NOTICES.search(flat)):
        inquiry = bool(_INQUIRY.search(flat))
        op = next((v for ln in lines if inquiry and _OP_DATE_LINE.search(ln) and (v := _datetime([ln, ln, ln]))
                   and not _BARE_TIME.match(v)), None)
        page = "inquiry" if inquiry else "history" if _HISTORY.search(flat) else "notifications"
        return {"kind": "avabet_page", "summary": {
                    "inquiry": "a payment inquiry on the AvaBet site (the player's appeal about a payment and its "
                               "state); the amount and the date are of the payment the inquiry is about",
                    "history": "the history of operations of the AvaBet account (a list; the amount and the time "
                               "are of the latest line)",
                    "notifications": "the notifications of the AvaBet site about deposits / withdrawals (a list; the "
                                     "amount and the time are of the latest one)"}[page],
                "method": method if inquiry else None, "amount": amount, "datetime": op or when, "status": status,
                "page": page, "screen_text": _visible(lines)}
    if site and _UNPAID.search(flat):
        topic = "deposit"  # "لديك طلب شحن حساب غير مدفوع" under the tabs "الإيداع / سحب الاموال"
    if site and _REQUESTS.search(flat) and (status or amount):
        # retest 11.12: the list of requests with one "Rejected" among them is the list, not an error message
        return {"kind": "withdrawal_request" if topic != "deposit" else "avabet_page",
                "summary": f"the list of {topic or 'withdrawal'} requests in the AvaBet history",
                "method": _page_method(lines, named, mlist), "amount": amount, "datetime": when, "status": status, "page": topic}
    if _REGISTERED.search(flat) and not (txn and amount):
        return {"kind": "avabet_page", "summary": "the AvaBet screen 'registration completed': the account is "
                "created, there is no payment on it", "page": "registration", "screen_text": _visible(lines)}
    # п.3: an error / a rule on the AvaBet site or in the wallet: the message itself is the content
    if error_line and (site or not amount) and not (txn and amount):
        return {"kind": "error_screen", "summary": ("an error / notice on the AvaBet site" if site else
                                                    "an error message") + (f" ({topic})" if topic else ""),
                "method": method, "status": "failed" if _FAILED.search(error_line) else None,
                "error_text": _error_text(lines, error_line), "page": topic}
    if site:
        if _REQUESTS.search(flat) and (status or amount):  # the list of requests in the AvaBet history
            return {"kind": "withdrawal_request" if topic != "deposit" else "avabet_page",
                    "summary": f"the list of {topic or 'withdrawal'} requests in the AvaBet history",
                    "method": _page_method(lines, named, mlist), "amount": amount, "datetime": when, "status": status, "page": topic}
        if len(named) >= 2 and not status and not amount:  # п.1: the page to choose a method, no request on it
            return {"kind": "avabet_page", "summary": f"the AvaBet page to choose a {topic or 'payment'} method "
                    f"(methods listed: {', '.join(named[:8])}); there is no request and no receipt on it",
                    "page": topic}
        if _FORM_HINT.search(flat) and status is None:  # п.1: the deposit form, the 50 EGP is the minimum hint
            return {"kind": "avabet_page", "summary": f"the AvaBet {topic or 'payment'} form (amount field, amount "
                    "buttons, minimum / maximum hint); nothing was paid or created on it yet", "method": method,
                    "page": topic}
        if topic == "withdrawal" and not (amount or status or (when and not _BARE_TIME.match(when))):
            # real screens 07.12: the cashier page of CI with logos only (OCR finds 0-1 method names)
            return {"kind": "avabet_page", "summary": "the AvaBet withdrawal page (methods to choose); there is "
                    "no request, no amount and no status on it", "method": method, "page": topic}
        if topic == "withdrawal":
            # retest 11.12 п.6 (DOCX OPay): "my withdrawal ... to OPay wallet 8059876543": the wallet the money goes to
            # is the player's own, it is not asked again
            return {"kind": "withdrawal_request", "summary": "a withdrawal request on the AvaBet site",
                    "method": _page_method(lines, named, mlist), "amount": amount, "datetime": when, "status": status,
                    "page": topic, "sender_last4": sender_last4}
        # п.2: the AvaBet deposit page ("Pending", the number for the transfer) is not a receipt from the wallet
        return {"kind": "avabet_page", "summary": f"a {topic or 'payment'} page / request on the AvaBet site "
                "itself, not a receipt or SMS from the wallet", "method": method, "amount": amount,
                "status": status, "page": topic, "screen_text": _visible(lines)}

    if not amount and not status and len(named) >= 2 and not txn:
        # retest 2.12 п.1: a list of methods (the cashier page without the logo / known titles): no request on it
        return {"kind": "avabet_page", "summary": f"a page with the list of {topic or 'payment'} methods "
                f"(methods listed: {', '.join(named[:8])}); there is no request, no receipt, no amount and no time "
                "on it", "page": topic}
    if status == "failed" and not amount:
        kind = "error_screen"
    elif _WITHDRAW.search(plain) and not direction and (amount or status or (when and not _BARE_TIME.match(when))):
        kind = "withdrawal_request"
    elif _RECEIPT.search(flat) or (amount and method) or (amount and (txn or _PHONE.search(flat))):
        # п.4: an SMS of the wallet is a receipt if it has the amount and a number or a transaction id
        kind = "payment_receipt"
    else:
        kind = "other"
    if kind == "other" and not (method or status):
        # no receipt words, no payment method, no status: whatever digits OCR found are noise, not an amount
        return {"kind": "photo", "summary": "no receipt, payment screen or error message: no payment text on it"}
    if kind == "payment_receipt" and (when is None or not _HAS_DATE.search(when)):
        # real files 16.12 (Orange Money JO): the date is lost on the SMS, but the reference "OJM-PAY-20261024182446…"
        # is the date and time of the transfer
        when = _date_from_reference(text, when) or when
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
            "sender_last4": sender_last4,
            "transaction_last4": re.sub(r"\W", "", txn.group(1))[-4:] if txn and kind == "payment_receipt" else None,
            # the full id stays on this server: only its hash is kept, to find the same receipt in another chat
            "_txn": txn.group(1) if txn and kind == "payment_receipt" else None,
            "direction": direction if kind == "payment_receipt" else None,
            "recipient_last4": re.sub(r"\D", "", recipient.group(1))[-4:] if recipient and kind == "payment_receipt"
            else None,
            "several": True if several and kind == "payment_receipt" else None}
