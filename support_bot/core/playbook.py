"""Retest 2.12: fixed answers for frequent wordings ("таблица формулировок").

The table gives, for a set of player wordings, the exact answer (and buttons) the bot must give. The model is
not trusted to guess these: the engine recognises the wording here (the player's own words, any language the
retest showed: EN / RU / AR, plus FR / SW where it is cheap), and the composer writes the answer below in the
reply language (the text is passed as a fact and as the KB entry, so the fallback and the fact check use it too).

``match(text)`` -> the key of a play or None. ``language_request(text)`` -> the language the player asks for.
Answers are in English: the composer translates them, keeping the steps, the order and the contacts.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .actions import Option
from .kb import KBEntry
from .reply_format import AFFILIATE_MANAGER, AGENT_BOT


@dataclass(frozen=True)
class Play:
    key: str
    category: str  # catalog key the dialogue switches to
    answer: str  # what to say (English; the composer writes it in the reply language)
    options: tuple[Option, ...] = ()
    note: str = ""  # extra instruction for the composer
    result: str = "Full"
    ru: str = ""  # the wording of the customer in Russian, where the document of 29.12 gives it
    link: str = ""  # the reply must have this link
    bare: bool = False  # nothing after the answer: no question and no buttons of the model

    def text(self, language: str | None = None) -> str:
        return self.ru if language == "ru" and self.ru else self.answer

    def kb_entry(self, language: str | None = None) -> KBEntry:
        return KBEntry(f"playbook-{self.key}", self.category, self.key, self.text(language))

    def fact(self, language: str | None = None) -> str:
        fact = ("answer with EXACTLY this content, written in the reply language (keep every step, the numbering, "
                "the menu paths with ►, the contacts and the numbers; translate the names of the sections; no extra "
                "conditions, no questions about the method or the status, no other topics): «" + self.text(language) + "»")
        return fact + (". " + self.note if self.note else "")


GUEST_PAYMENT = (  # edits of 29.12, п.3.3
    "To check your payment, please log in to your account and send your request again. If you cannot log in, tap "
    "Forgot password on the login screen. If that does not help, write to support-en@ava.bet from the email linked "
    "to your account and include your account number or phone number")
GUEST_PAYMENT_RU = (
    "Чтобы проверить платеж, войдите в аккаунт и отправьте запрос снова. Если не получается войти, нажмите Забыли "
    "пароль на экране входа. Если не помогло, напишите на support-en@ava.bet с почты, указанной в аккаунте, и укажите "
    "номер аккаунта или телефон")
_STATUS_PATHS = ("• on the full version of the site: Personal account ► History\n"
                 "• on the mobile version: Personal account ► Profile ► Transfer history\n"
                 "• in the app: Menu ► History")
_STATUS_PATHS_RU = ("• на полной версии сайта: Личный кабинет ► История\n"
                    "• на мобильной версии: Личный кабинет ► Профиль ► История переводов\n"
                    "• в приложении: Меню ► История")

PLAYS: dict[str, Play] = {p.key: p for p in (
    Play("withdraw_declined", "withdrawal",
         "A withdrawal goes through if:\n"
         "1. The details are the same as for the deposit and belong to you\n"
         "2. The deposit was wagered with bets at odds of 1.1 or higher\n"
         "3. There is no bonus with unfulfilled conditions\n"
         "4. The daily withdrawal limit is not exceeded\n"
         "If all of this is met, the payment method may have declined the withdrawal: try again later or use "
         "another method.",
         note="Do not ask which method or what status: the conditions are the answer"),
    Play("how_withdraw", "withdrawal",
         "Withdrawal: Personal account ► Withdraw funds. The methods, the minimum and the maximum are shown when "
         "you create the request. You can withdraw only with the method you used for the deposit. Terms: e-wallets "
         "and cryptocurrency up to 24 hours.",
         note="'cash out' here means withdrawing money, NOT the Cash Out of a bet: do not talk about bets"),
    Play("code_clarify", "account",
         "Which code do you need: for logging in, for a deposit or for a withdrawal?",
         options=(Option("code:login", "When logging in"), Option("code:deposit", "For a deposit"),
                  Option("code:withdrawal", "For a withdrawal")),
         note="ONE short question, the buttons are attached by the system", result="Partial"),
    Play("code_withdrawal", "withdrawal",
         "1. Check that the phone number in your profile is correct and the SMS memory of the phone is not full\n"
         "2. Wait 5 minutes and request the code again"),
    Play("verify_email", "registration",
         "Confirming takes a couple of minutes:\n"
         "• on the full version of the site: Personal account ► the icon next to the e-mail in \"Personal data\"\n"
         "• on the mobile version: Personal account ► Personal data ► Edit ► the pencil next to the e-mail\n"
         "Open the link from the letter. A confirmed e-mail is needed for withdrawals, for restoring access and for "
         "letters to support.",
         options=(Option("email:done", "Confirmed"), Option("email:not_received", "No letter came"),
                  Option("email:wrong", "Wrong e-mail")),
         note="Do not ask whether they want to change the e-mail: the buttons are attached by the system"),
    Play("email_not_received", "registration",
         "Check the Spam folder and that the e-mail in your profile is written correctly, wait a few minutes and "
         "request the letter again in the same place in your profile. If the address has a mistake, tap "
         "\"Wrong e-mail\"."),
    Play("change_email", "account",
         "The e-mail is changed through support. Write from your NEW e-mail to support-en@ava.bet and attach:\n"
         "1. Your account number and the old e-mail\n"
         "2. A photo of your document\n"
         "3. A selfie with a sheet of paper on which the old and the new e-mail, the date and the phrase "
         "\"I confirm the change of data\" are written",
         note="Never suggest changing the e-mail yourself in the profile (no pencil, no Personal data)"),
    Play("bonus", "bonuses",
         "A bonus is credited if:\n"
         "1. Before the deposit the consent \"Take part in bonus promotions\" was ticked\n"
         "2. The personal data are filled in and the phone is confirmed\n"
         "3. The deposit is not less than the minimum and was made during the promotion\n"
         "A promo code is entered in the bet slip; all your promo codes are in Personal account ► Promo ► Check "
         "promo code.",
         note="Do NOT ask whether money did not arrive after a deposit or a withdrawal: it is a question about a "
              "bonus. Do not give any e-mail now"),
    Play("cashback_clarify", "bonuses",
         "Could you tell me what you mean: cashback, a refund or a withdrawal?",
         options=(Option("cb:vip", "VIP cashback"), Option("cb:refund", "Refund"), Option("cb:withdraw", "Withdrawal")),
         note="ONE short question, the buttons are attached by the system", result="Partial"),
    Play("vip_cashback", "bonuses",
         "Cashback is credited in points for lost bets in the casino and live casino; its size depends on the level "
         "1–8. To get it: Personal account ► VIP casino cashback ► Claim. The amount goes to the main account."),
    Play("register", "registration",
         "Tap Registration on the site, choose a convenient method, fill in the fields and tap Register. After that "
         "fill in your personal data and confirm your phone and e-mail."),
    Play("balance", "deposit",
         "All deposits and withdrawals are in Personal account ► Transfer history, the bets of the last 30 days "
         "are in Personal account ► Bet history. If the amount does not add up, look at the status of the last "
         "operation in the transfer history. Money does not reach the balance while a deposit is being processed "
         "or if it was declined. The amount of a withdrawal is taken from the balance right after the request is "
         "created.\n\nWhat is the difference about?",
         options=(Option("top:deposit_missing", "Deposit not received"),
                  Option("top:withdrawal_missing", "Withdrawal not received"),
                  Option("bal:bet", "Winnings or bet missing")),
         result="Partial"),
    Play("bet_missing", "sport",
         "Please check the bet in Personal account ► Bet history. If it was settled incorrectly, you can create a "
         "payment request: write to payment-support@ava.bet with the date and the amount of the bet."),
    Play("auth_2fa", "account",
         "The 2FA code changes every 30 seconds: enter the newest one. If you saved the secret key, you can turn "
         "2FA off yourself: Personal account ► Security ► Two-factor authentication. If you have no key, write "
         "from your confirmed e-mail to support-en@ava.bet: your account number and a photo of your passport "
         "against a sheet of paper with today's date.",
         note="It is about the two-factor authentication code (2FA), NOT about the verification of documents"),
    Play("recipient_number", "deposit",
         "The right number for the transfer is the one shown in your deposit request on the AvaBet site "
         "(Personal account ► Deposit ► the method). Send the money only to that number and check it digit by "
         "digit before sending; a number someone gives you in a chat or a message is not ours. If you have "
         "already sent the money, send the receipt or the SMS from the wallet.",
         note="Answer only this; do not ask how much time has passed, the method or the amount, and attach no "
              "buttons"),
    # Edits of 29.12, п.1: under 24 hours - the term, where to look and "write here after 24 hours"; no question, no buttons
    Play("within_norm_deposit", "deposit",
         "I understand you are waiting for your money. Crediting can take up to 24 hours from the moment of the "
         "payment, and this time has not passed yet.\n\nYou can see the payment status in the transaction history:\n"
         + _STATUS_PATHS + "\n\nIf the money has not arrived 24 hours after the payment, write to us in this chat and "
         "we will check everything",
         ru="Понимаю, что вы ждете деньги. Зачисление может занять до 24 часов с момента платежа, этот срок еще не "
            "истек.\n\nСтатус платежа можно посмотреть в истории операций:\n" + _STATUS_PATHS_RU
            + "\n\nЕсли через 24 часа после платежа деньги не придут, напишите нам в этот чат, и мы все проверим",
         note="Do not ask anything, do not offer to wait or to check something", bare=True),
    Play("within_norm_withdrawal", "withdrawal",
         "I understand you are waiting for your money. A withdrawal can take up to 24 hours from the moment of the "
         "request, and this time has not passed yet.\n\nYou can see the status of the withdrawal in the transaction "
         "history:\n" + _STATUS_PATHS + "\n\nIf the money has not arrived 24 hours after the request, write to us in "
         "this chat and we will check everything",
         ru="Понимаю, что вы ждете деньги. Вывод может занять до 24 часов с момента создания заявки, этот срок еще не "
            "истек.\n\nСтатус вывода можно посмотреть в истории операций:\n" + _STATUS_PATHS_RU
            + "\n\nЕсли через 24 часа после создания заявки деньги не придут, напишите нам в этот чат, и мы все проверим",
         note="Do not ask anything, do not offer to wait or to check something", bare=True),
    # ...over 24 hours: which method (the buttons of the GEO, or the player writes it)
    Play("method_deposit", "deposit",
         "I am sorry your money has not arrived yet. Let us check the payment. Which payment method did you use?",
         ru="Жаль, что деньги еще не пришли. Давайте проверим платеж. Каким способом вы пополняли счет?"),
    Play("method_deposit_manual", "deposit",
         "I am sorry your money has not arrived yet. Let us check the payment. Please write which payment method you "
         "used: the name of the wallet, bank or payment system",
         ru="Жаль, что деньги еще не пришли. Давайте проверим платеж. Напишите, пожалуйста, каким способом вы пополняли "
            "счет: название кошелька, банка или платежной системы"),
    Play("method_withdrawal", "withdrawal",
         "I am sorry your money has not arrived yet. Let us check the withdrawal. Which method did you choose for it?",
         ru="Жаль, что деньги еще не пришли. Давайте проверим вывод. Какой способ вывода вы выбрали?"),
    Play("method_withdrawal_manual", "withdrawal",
         "I am sorry your money has not arrived yet. Let us check the withdrawal. Please write which method you chose "
         "for it: the name of the wallet, bank or payment system",
         ru="Жаль, что деньги еще не пришли. Давайте проверим вывод. Напишите, пожалуйста, какой способ вывода вы "
            "выбрали: название кошелька, банка или платежной системы"),
    # Edits of 29.12, п.5: the affiliate programme and the agent programme
    Play("affiliate", "partnership",
         f"Our manager will tell you about the affiliate program. Write to them on Telegram: {AFFILIATE_MANAGER}",
         ru=f"О партнерской программе вам расскажет наш менеджер. Напишите ему в Telegram: {AFFILIATE_MANAGER}",
         link=AFFILIATE_MANAGER, bare=True),
    Play("affiliate_rewards", "partnership",
         "The manager of the affiliate program will tell you the size of the rewards and the payout terms. Write to "
         f"them on Telegram: {AFFILIATE_MANAGER}",
         ru="Размер наград и условия выплат вам назовет менеджер партнерской программы. Напишите ему в Telegram: "
            f"{AFFILIATE_MANAGER}", link=AFFILIATE_MANAGER, bare=True),
    Play("agent", "partnership", f"To become an agent, leave a request through this bot: {AGENT_BOT}",
         ru=f"Чтобы стать агентом, оставьте заявку через этот бот: {AGENT_BOT}",
         note="Give no other details of the agent program", link=AGENT_BOT, bare=True),
    Play("agent_rewards", "partnership", f"You can leave a request through this bot: {AGENT_BOT}",
         ru=f"Вы можете оставить заявку через этот бот: {AGENT_BOT}",
         note="Give no other details of the agent program: no terms, no commission", link=AGENT_BOT, bare=True),
    Play("program_clarify", "partnership", "Could you please tell me which program you are asking about?",
         ru="Подскажите, пожалуйста, о какой программе вы спрашиваете?",
         options=(Option("prog:affiliate", "Affiliate program"), Option("prog:agent", "Agent program")),
         note="ONE short question, the buttons are attached by the system", result="Partial"),
    Play("guest_payment", "deposit", GUEST_PAYMENT, ru=GUEST_PAYMENT_RU, bare=True,
         note="The player is NOT logged in: without the account the payment cannot be checked. Do not ask how much "
              "time has passed, the method, the amount or a receipt, and do not offer an operator"),
    Play("language", "greeting", "I will answer in your language, please describe your question.",
         note="Reply ONLY in the reply language. Never say you did not understand", result="Partial"),
)}

# ------------------------------------------------------------------------- wordings

_BET_WORDS = re.compile(r"\bbet|\bwager|ставк|купон|coupon|\bpari|رهان|الرهان|مراهن|الكوبون|apuesta|bahis|ticket|"
                        r"\bdau\b|\bodds?\b|коэф", re.I)
_NOT_ARRIVED = re.compile(
    r"not (?:yet )?(?:arriv|receiv|credit|come|reach)|did ?n[o']t (?:arrive|come|get|reach)|haven'?t (?:got|received)|"
    r"не (?:пришл|пришел|пришёл|поступ|зачисл|дошл)|مجتش|مجاش|مجاتيش|موصلتش|موصلش|منزلتش|منزلش|لم (?:تصل|يصل)|"
    r"pas (?:reçu|arrivé|crédité)|haija(?:fika|ingia)", re.I)

WITHDRAW_DECLINED = re.compile(
    r"\b(?:can'?t|cannot|can not|unable to|could ?n'?t|not able to)\s+(?:make an? |do an? )?withdraw|"
    r"withdrawal (?:problem|issue|error)|problem with (?:my |the )?withdraw|"
    r"withdraw(?:al)?\s+(?:request\s+)?(?:was |is |got |has been |been )?(?:declined|rejected|refused|cancell?ed|denied)|"
    r"(?:declined|rejected|refused|cancell?ed) withdraw|"
    r"не (?:могу|получается|выходит) (?:сделать )?вывести|не выводит|вывод\w* (?:отклон|отмен)|"
    r"отклон\w* вывод|отмен\w* вывод|проблем\w* с вывод|"
    r"رفض (?:طلب )?(?:ال)?سحب|(?:ال)?سحب (?:ا?ت?رفض|مرفوض|بيترفض|اتلغى|اتلغي)|اترفض (?:ال)?سحب|"
    r"(?:مش|ما|مو) (?:عارف|عارفه|قادر|قادره|بقدر|اقدر|أقدر)\s+(?:ا|أ)سحب|لا (?:ا|أ)ستطيع (?:ال)?سحب|"
    r"مشكل[ةه] (?:في |فى |ب)?(?:ال)?سحب|"
    r"(?:impossible de|je ne peux pas|je n'arrive pas à) retirer|retrait (?:refusé|rejeté|annulé)|"
    r"siwezi kutoa", re.I)
HOW_WITHDRAW = re.compile(
    r"\bcash ?-?out\b|\bhow (?:can|do|to|should) (?:i |we )?(?:make a |do a )?withdraw|"
    r"\b(?:i )?(?:want|wanna|would like|need) to (?:withdraw|take out my money|cash out)|"
    r"\bmin(?:imum|\.)? (?:amount (?:for|of|to) )?withdraw|\bwithdraw(?:al)? (?:minimum|limit|methods?|options?)\b|"
    r"как (?:мне )?(?:вывести|снять|сделать вывод)|хочу (?:вывести|снять|сделать вывод)|"
    r"минимальн\w* (?:сумм\w* )?(?:для )?вывод|"
    r"(?:عايز|عاوز|عايزه|عاوزه|حابب|اريد|أريد|بدي|ابغى|أبغى)\s+(?:ا|أ)?سحب|"
    r"(?:ازاي|إزاي|كيف|ازاى)\s+(?:ا|أ)سحب|كيفي[ةه] (?:ال)?سحب|طريق[ةه] (?:ال)?سحب|"
    r"(?:ال)?حد (?:ال)?(?:ا|أ)دن[ىي] (?:لل)?سحب|"
    r"comment (?:faire un )?retir|je veux retirer|jinsi ya kutoa|nataka kutoa", re.I)
_CODE_WORDS = re.compile(r"\bcode\b|\bcodes\b|\botp\b|\bsms\b|код|смс|كود|الكود|رمز|الرمز|\bmsimbo\b", re.I)
CODE_REQUEST = re.compile(
    r"^\W*(?:the\s+)?code\W*$|send (?:me )?(?:the |a |my )?code|confirmation code|verification code|\botp\b|"
    r"\bno sms\b|(?:do ?n'?t|did ?n'?t|do not|did not|not|never|can'?t|cannot)\s+(?:receive|get|getting|receiving)\s+"
    r"(?:the |any |my |a )?(?:phone )?(?:sms|code|otp)|(?:sms|code|otp) (?:is )?not (?:coming|received|arriving)|"
    r"пришлите код|отправьте код|пришли код|скиньте код|не (?:приходит|пришл\w*|пришел|пришёл) (?:смс|sms|код)|"
    r"код подтверждени|код не (?:приходит|пришел|пришёл)|нет смс|^\W*код\W*$|"
    r"(?:ابعت|ابعتلي|ارسل|أرسل|ارسلي)\s+(?:لي )?(?:ال)?(?:كود|رمز)|^\W*(?:ال)?كود\W*$|رمز (?:ال)?(?:تحقق|تأكيد|تاكيد)|"
    r"(?:ال)?(?:كود|رمز|رسال[ةه]) (?:مش |ما |مبي|لم |ما ب)\S*|(?:مش|ما) (?:بيجيلي|بيوصلني|وصلني|جالي) (?:ال)?(?:كود|رمز|رسال)|"
    r"lazima code|sipati (?:msimbo|code|sms)|je ne reçois pas (?:le )?(?:code|sms)", re.I)
_CODE_LOGIN = re.compile(r"log ?in|sign ?in|\bpassword|вход|войти|логин|парол|الدخول|دخول|اسجل دخول|تسجيل الدخول|"
                         r"كلمة (?:ال)?سر|connexion|kuingia", re.I)
_CODE_DEPOSIT = re.compile(r"deposit|top ?up|пополн|депозит|ايداع|إيداع|الايداع|الإيداع|شحن|dépôt|recharg", re.I)
_CODE_WITHDRAW = re.compile(r"withdraw|вывод|вывести|سحب|retrait|kutoa", re.I)
_CODE_REGISTER = re.compile(r"regist|sign ?up|регистр|التسجيل|تسجيل|inscri|usajili", re.I)
_PROMO = re.compile(r"promo ?code|промо|برومو|كود (?:ال)?(?:خصم|بونص|بونس)|code promo", re.I)

CHANGE_EMAIL = re.compile(
    r"\b(?:change|update|edit|correct|fix|replace)\s+(?:my |the )?(?:e-?mail|mail)|wrong e-?mail|"
    r"(?:entered|typed|wrote|made) (?:a |the )?(?:wrong|mistake|incorrect)\w* (?:in (?:my |the )?)?e-?mail|new e-?mail|"
    r"(?:смен\w*|измен\w*|помен\w*|исправ\w*)\s+(?:мою |мой |свою )?(?:почт|e-?mail|имейл|емейл|электронн)|"
    r"(?:неправильн|неверн|ошибочн)\w* (?:почт|e-?mail)|ошиб\w* в (?:почте|e-?mail|адресе почты)|почта с ошибкой|"
    r"(?:تعديل|تغيير|تغير|اغير|أغير|غير|عدل|اعدل|أعدل|تصحيح)\s+(?:ال)?(?:بريد|ايميل|إيميل|إيميلي|ايميلي|جيميل)|"
    r"(?:ال)?(?:ايميل|إيميل|بريد\S*)\s+(?:غلط|خطأ|خطا)|"
    r"changer (?:mon |d'|l')?(?:e-?mail|adresse)|badilisha (?:barua pepe|email)", re.I)
VERIFY_EMAIL = re.compile(
    r"\b(?:confirm|verify|activate|validate)\w*\s+(?:my |the |your )?(?:e-?mail|mail)|"
    r"e-?mail (?:confirmation|verification|activation)|"
    r"(?:подтверд|подтвержд|активир|верифицир)\w*\s+(?:мою |мой |свою )?(?:почт|e-?mail|имейл|емейл|электронн)|"
    r"(?:تأكيد|تاكيد|تفعيل|توثيق|اكد|أكد|افعل|أفعل)\s+(?:ال)?(?:بريد|ايميل|إيميل|ايميلي|إيميلي|جيميل)|"
    r"(?:confirmer|vérifier|activer) (?:mon |l'|mon adresse )?(?:e-?mail|adresse)|thibitisha (?:barua pepe|email)",
    re.I)
_BONUS_WORDS = re.compile(r"bonus|promo ?code|free ?spins?|free ?bets?|бонус|промокод|промо-?код|фриспин|фрибет|"
                          r"بونص|بونس|بونيس|مكاف[أا]?[ةه]|المكاف[أا]?[ةه]|برومو|فري ?سبين|لفات مجاني|"
                          r"code promo|bonasi", re.I)
_BONUS_ASK = re.compile(
    r"where|not (?:yet )?(?:credited|received|given|added|come|arriv)|did ?n'?t (?:get|receive|come)|haven'?t (?:got|"
    r"received)|give|\bget\b|how (?:can|do) i|want|missing|"
    r"где|не (?:пришел|пришёл|пришл|начисл|получил|дали|зачисл|вижу)|дайте|дай|хочу|получить|как получ|нет бонус|"
    r"فين|وين|اين|أين|مجاش|مجتش|منزلش|نزلش|ما نزل|لم (?:يصل|تصل|ينزل|يتم)|عايز|عاوز|اريد|أريد|ازاي|إزاي|كيف|"
    r"اخد|آخد|احصل|أحصل|ابغى|بدي|"
    r"où|pas reçu|je veux|comment avoir|wapi|nataka", re.I)
_WAGER = re.compile(r"wager|rollover|play ?through|отыгр|вейджер|прокрут|اشتراط|تحويل البونص|"
                    r"switch to (?:the )?bonus|бонусный счет|бонусный счёт", re.I)
_CASHBACK = re.compile(r"cash ?-?back|кэш ?-?б[еэ]к|кеш ?-?б[еэ]к|كاش ?باك|كاشباك", re.I)
_CASHBACK_EXPLICIT = re.compile(r"\bvip\b|casino|казино|live|كازينو|كازينوهات|where|my cash|где|мой|فين|وين|اين|أين|"
                                r"بتاعي|claim|забрать|получить|level|уровень", re.I)
_REFUND_AMBIGUOUS = re.compile(r"^\W*(?:ال)?(?:استرداد|استرجاع)\W*$|^\W*(?:the )?cash ?-?back\W*$|"
                               r"^\W*(?:кэшбэк|кешбек|кэшбек|кешбэк)\W*$|^\W*كاش ?باك\W*$", re.I)
REGISTER = re.compile(
    r"\b(?:i )?(?:want|wanna|would like|need) to (?:register|sign ?up|create an account|open an account)|"
    r"\bhow (?:can|do|to|should) (?:i |we )?(?:register|sign ?up|create an account|open an account)|"
    r"^\W*(?:register|registration|sign ?up)\W*$|"
    r"как (?:мне )?(?:зарегистрир|создать аккаунт|завести аккаунт)|хочу (?:зарегистрир|создать аккаунт)|"
    r"(?:عايز|عاوز|عايزه|عاوزه|اريد|أريد|حابب|بدي|ابغى|أبغى)\s+(?:ا|أ)?سجل|(?:عايز|عاوز|اريد|أريد)\s+(?:ال)?تسجيل|"
    r"(?:ازاي|إزاي|كيف|ازاى)\s+(?:ا|أ)سجل|(?:ازاي|إزاي|كيف)\s+(?:ا|أ)عمل حساب|(?:عايز|عاوز)\s+(?:ا|أ)عمل حساب|"
    r"comment (?:m'?)?inscri|je veux (?:m'?)?inscri|jinsi ya kujisajili|nataka kujisajili", re.I)
_REGISTER_PROBLEM = re.compile(r"error|can'?t|cannot|unable|fail|ошибк|не (?:могу|получается)|خطأ|خطا|مش (?:عارف|قادر)|"
                               r"مشكل|erreur|code|код|كود|رمز|sms|смс", re.I)
BALANCE = re.compile(
    r"where(?:'s| is) my (?:balance|money on the account)|my balance (?:is )?(?:wrong|missing|gone|disappeared|zero)|"
    r"balance (?:is )?(?:missing|gone|disappeared|wrong)|"
    r"где (?:мой |мои )?(?:баланс|деньги на (?:счете|счёте|балансе))|(?:пропал|исчез|обнулился) (?:мой )?баланс|"
    r"баланс (?:пропал|исчез|не сходится|обнулился)|"
    r"(?:اين|أين|فين|وين)\s+(?:ال)?رصيد|رصيدي\s+(?:فين|راح|اختفى|اختفي|ضاع|مش ظاهر|صفر)|(?:ال)?رصيد\s+(?:اختفى|اختفي|راح)|"
    r"où est mon solde|salio langu (?:liko )?wapi", re.I)
CHECK_DEPOSIT = re.compile(
    r"check (?:my |the )?deposit|проверьте (?:мой |моё |мое )?(?:депозит|пополнение)|проверить (?:мой )?(?:депозит|пополнение)|"
    r"(?:تحقق|اتحقق|راجع|شوف|شوفلي|شيك)\s+(?:من\s+|على\s+)?(?:ال)?(?:ا|إ|أ)يداع|vérifie[rz]? (?:mon )?dépôt", re.I)
AUTH_2FA = re.compile(
    r"authenticat\w* (?:failed|error|not work|problem)|(?:failed|wrong|invalid) (?:2fa|authenticat)|"
    r"\b2fa\b.{0,30}(?:not|wrong|invalid|fail|lost|error)|google authenticator.{0,30}(?:not|wrong|invalid|fail|lost)|"
    r"не прош\w* аутентификац|ошибк\w* аутентификац|аутентификац\w* не прош|"
    r"(?:2fa|двухфакторн\w*).{0,30}(?:не (?:подходит|работает|проходит)|ошибк|неверн)|"
    r"(?:لم|ما) (?:يتم|تتم|تمت|تم) (?:ال)?مصادق|فشل(?:ت)? (?:ال)?مصادق|(?:ال)?مصادق[ةه] (?:فشلت|فشل|مش|غلط)|"
    r"خط[أا] (?:في |فى )?(?:ال)?مصادق|^\W*(?:ال)?مصادق[ةه]\W*$|"
    r"échec (?:de l'?)?authentification|authentification (?:échouée|a échoué)", re.I)

# "I did all of that and it is still declined" after the withdrawal conditions / the bonus conditions
ALL_DONE = re.compile(
    r"\ball (?:the )?(?:conditions|requirements|of (?:this|that|them))?\s*(?:are |is |were )?(?:met|done|fulfilled|ok|fine|"
    r"correct)|everything (?:is |was )?(?:done|met|ok|fine|correct|right)|i (?:did|have done|met|fulfilled) "
    r"(?:all|everything)|(?:still|again) (?:declined|rejected|refused|cancell?ed|not credited|no bonus)|"
    r"(?:declined|rejected) again|"
    r"(?:все|всё) (?:условия )?(?:выполн|соблюд|сделал|сделано|в порядке|так)|(?:снова|опять|всё равно|все равно) "
    r"(?:отклон|отмен|не (?:начисл|пришел|пришёл|дали))|"
    r"كل(?:ه)? (?:تمام|مظبوط|صح|الشروط)|(?:عملت|نفذت|طبقت) كل|(?:اترفض|رفض|مرفوض) (?:تاني|تانى|مرة تانية|ثاني)|"
    r"(?:برضو|برضه|لسه) (?:اترفض|مرفوض|مجاش|منزلش)|"
    r"tout est (?:fait|ok|rempli|correct)|(?:encore|toujours) refusé", re.I)

# Retest 2.12 п.8: "the money did not come" (no word deposit / withdrawal) - the engine asks which one
MONEY_NOT_ARRIVED = re.compile(
    r"(?:ال)?فلوس\S*\s*(?:لسه\s*|لسة\s*|ليسه\s*|ليسة\s*|لحد دلوقتي\s*|لسا\s*)?(?:ما\s*)?(?:مجتش|ماجتش|مجاتش|مجاتيش|"
    r"جتش|موصلتش|ماوصلتش|وصلتش|منزلتش|نزلتش|مظهرتش|لم تصل|لم تأت|ما وصلت|ما وصلتش|مش واصل\S*|مش نازل\S*)|"
    r"(?:my )?money (?:has |have )?(?:not|n't|never)\s*(?:yet\s*)?(?:arrived|come|been credited|reached|received)|"
    r"(?:money|funds) (?:did ?n'?t|didnt) (?:arrive|come|reach)|haven'?t (?:got|received) (?:my |the )?money|"
    r"деньги (?:ещё |еще |так и )?не (?:пришли|поступили|дошли|зачислились)|не (?:пришли|поступили|дошли) деньги|"
    r"l'argent (?:n'est )?(?:pas|toujours pas) (?:arrivé|reçu)|pesa (?:bado )?haija(?:fika|ingia)", re.I)


# Retest 8.12 п.9: "правильный ли номер получателя?" got the 12 category buttons
RECIPIENT_NUMBER = re.compile(
    r"(?:recipient|receiver|beneficiary|transfer|deposit|payment|agent)'?s? (?:number|phone|wallet)|"
    r"(?:is |is this |is the )(?:this |the )?(?:number|wallet) (?:correct|right|ok|valid|yours)|"
    r"(?:which|what) number (?:should|do|to|must) (?:i )?(?:send|transfer|pay)|"
    r"номер (?:получателя|для (?:перевода|оплаты|пополнения)|кошелька получателя)|"
    r"(?:правильн|верн)\w* (?:ли )?(?:этот )?номер|номер (?:правильн|верн)\w*|на какой номер (?:перев|отправ|плат)|"
    r"رقم (?:ال)?(?:مستلم|مستقبل|محول (?:له|اليه|إليه)|تحويل|التحويل|الايداع|الإيداع|المحفظ[ةه] اللي)|"
    r"(?:ال)?رقم (?:ده |دا |هذا )?(?:صح|صحيح|مظبوط|سليم)|(?:هل|ده|دا) (?:ال)?رقم (?:صح|صحيح|مظبوط)|"
    r"(?:احول|أحول|ابعت|اودع|أودع) (?:على|علي|ل) (?:انهي|أنهي|اي|أي) رقم|"
    r"num[ée]ro (?:du )?(?:destinataire|b[ée]n[ée]ficiaire|de (?:transfert|d[ée]p[ôo]t))|"
    r"(?:ce|le) num[ée]ro (?:est )?(?:correct|bon)|n[aá]mbari ya (?:mpokeaji|kutuma)", re.I)


# ------------------------------------------------- partner / agent programmes (edits of 29.12, п.5)

_AGENT = re.compile(
    r"(?:becom(?:e|ing)|be|work(?:ing)? as|register as|apply (?:as|to be)|join as)\s+(?:(?:an?|your|the|avabet|payment|cash|"
    r"betting|official)\s+)*agents?\b|\bagents?'?s?\s+(?:program(?:me)?|scheme|application|commission|network)\b|"
    r"\bagents?\s+(?:or|and|vs\.?)\s+(?:affiliat|partner)|агентск\w+|(?:стать|быть|работать|хочу)\s+(?:\w+\s+)?агент(?:ом|ами)|"
    r"(?:اكون|أكون|اصبح|أصبح|تصبح|ابقى|أبقى|ابقي|اشتغل|أشتغل|اعمل|أعمل)\s+(?:ك|كـ)?(?:ال)?وكيل|"
    r"(?:برنامج|نظام)\s+(?:ال)?(?:وكلاء|وكيل|وكالة|وكاله)|(?:عايز|عاوز|اريد|أريد|طلب)\s+(?:ال)?(?:وكال[ةه]|توكيل)|"
    r"(?:devenir|être)\s+(?:un\s+)?agent|programme\s+(?:d['’]|des\s+)agents?|"
    r"(?:ser|hacerme|convertirme en)\s+(?:un\s+)?agente|programa de agentes|"
    r"(?:acente|bayi|ajan)\s+ol\w*|(?:acente|bayi)lik|(?:kuwa|niwe)\s+wakala|mpango wa (?:ma)?wakala", re.I)
_AFFILIATE = re.compile(
    r"affiliat|\bpartner(?:ship)?s?\s+program|(?:becom(?:e|ing)|be)\s+(?:(?:an?|your|avabet)\s+)*partner\b|"
    r"партн[её]рск\w+\s+(?:програм|или|и\s)|партн[её]рк[аиуе]\b|афф?илиат|(?:стать|быть)\s+(?:\w+\s+)?партн[её]ром|у меня есть партн|"
    r"(?:برنامج|نظام)\s+(?:ال)?(?:شراك[ةه]|شركاء|شريك|احال[ةه]|إحال[ةه]|تسويق)|[اأ]فل[يى]+[تي]+ت?|التسويق بالعمول[ةه]|"
    r"(?:اكون|أكون|اصبح|أصبح|ابقى|أبقى)\s+شريك|"
    r"\baffili|devenir\s+(?:un\s+)?partenaire|programme\s+(?:de\s+)?parten|afiliad|programa de (?:socios|afili)|"
    r"ortakl[ıi]k program|partner ol|mpango wa (?:washirika|ushirika)|kuwa mshirika", re.I)
# inside the conversation about the programmes a single word is enough
_AGENT_WORD = re.compile(r"\bagents?\b|агент|وكيل|وكلاء|agente|wakala|acente|bayi", re.I)
_AFFILIATE_WORD = re.compile(r"\bpartner|партн|شريك|شراك|partenaire|socio|ortak|mshirika", re.I)
_REWARD_WORDS = (r"rewards?|commissions?|earnings|награ[дж]\w*|вознагражд\w*|комисси\w*|(?:ال)?مكاف[آأا]+ت|(?:ال)?عمول\w*|"
                 r"r[ée]compenses?|recompensas?|comisi[oó]n\w*|ödül\w*|komisyon\w*|zawadi|kamisheni")
_COUNTED = (r"calculat\w*|comput\w*|accru\w*|начисл\w*|счита\w*|рассчит\w*|(?:ال)?احتساب|(?:ب?ت|ي)?(?:ت)?حسب|(?:طريق[ةه]|كيفي[ةه]) حساب|"
            r"calcul\w*|hesapla\w*|hukokotolewa|hesabiwa|huhesabiwa")
REWARDS = re.compile(rf"(?<!\w)(?:{_REWARD_WORDS})(?!\w).{{0,40}}?(?<!\w)(?:{_COUNTED})(?!\w)|"
                     rf"(?<!\w)(?:{_COUNTED})(?!\w).{{0,40}}?(?<!\w)(?:{_REWARD_WORDS})(?!\w)", re.I)
_REWARDS_IN_CONTEXT = re.compile(
    rf"(?<!\w)(?:{_REWARD_WORDS})(?!\w)|payouts?|\bearn|\bpaid\b|\bpay me\b|percent|\d\s*%|rev ?share|\bcpa\b|"
    r"how much (?:do|can|will|would) (?:i|you|we)|выплат|процент|заработ|зарабат|плат(?:ят|ите|ить)|доход|ревшар|"
    r"сколько .{0,20}(?:получ|плат)|(?:ا|أ|ال)رباح|نسب[ةه]|(?:ا|أ|ه|ح)كسب|بتدفع|r[ée]mun[ée]r|gagn|gan(?:o|ar|ancia)|cu[aá]nto|"
    r"kazan|ne kadar|malipo|asilimia|kiasi gani", re.I)


def program(text: str, in_context: bool = False) -> str | None:
    """Which programme the player's words name: "affiliate", "agent", "both" or None."""
    t = text or ""
    agent = bool(_AGENT.search(t) or in_context and _AGENT_WORD.search(t))
    affiliate = bool(_AFFILIATE.search(t) or in_context and _AFFILIATE_WORD.search(t))
    return "both" if agent and affiliate else "agent" if agent else "affiliate" if affiliate else None


def asks_rewards(text: str, in_context: bool = False) -> bool:
    """"How are rewards calculated?". Without a word about a programme a bonus, cashback or a payment fee is not it."""
    t = text or ""
    if in_context:
        return bool(REWARDS.search(t) or _REWARDS_IN_CONTEXT.search(t))
    return bool(REWARDS.search(t)) and not any(
        rx.search(t) for rx in (_BONUS_WORDS, _CASHBACK, _CODE_DEPOSIT, _CODE_WITHDRAW, _BET_WORDS))


_QUESTION = re.compile(
    r"^\W*(?:how|what|when|where|why|which|who|can|could|do|does|is|are|как|что|сколько|когда|где|куда|почему|зачем|какой|"
    r"какая|какие|каким|можно|كيف|ازاي|إزاي|ازاى|متى|امتى|إمتى|كم|بكام|فين|وين|اين|أين|ليه|لماذا|هل|ما هي|ما هو|ايه|إيه|"
    r"comment|combien|quand|où|pourquoi|quel\w*|est-ce|c[oó]mo|cu[aá]nto|cu[aá]ndo|d[oó]nde|por qu[eé]|nasıl|ne zaman|"
    r"neden|kaç|jinsi|lini|wapi|kwa nini)(?!\w)", re.I)


def is_question(text: str) -> bool:
    """The player asks something: such a message is never answered with a goodbye (edits of 29.12, п.5.2.6)."""
    return _words(text) >= 2 and bool(re.search(r"[?؟]", text) or _QUESTION.search(text))


def _words(text: str) -> int:
    return len(re.findall(r"[^\W\d_]+", text or ""))


def match(text: str) -> str | None:
    """The play for the player's own words, or None (the usual flow)."""
    t = (text or "").strip()
    if not t:
        return None
    if CHANGE_EMAIL.search(t):
        return "change_email"
    if VERIFY_EMAIL.search(t):
        return "verify_email"
    if AUTH_2FA.search(t):
        return "auth_2fa"
    if _CASHBACK.search(t) or _REFUND_AMBIGUOUS.search(t):
        if _REFUND_AMBIGUOUS.search(t) or not _CASHBACK_EXPLICIT.search(t):
            return "cashback_clarify"
        return "vip_cashback"
    promo = bool(_PROMO.search(t))
    if _BONUS_WORDS.search(t) and not _WAGER.search(t) and (_BONUS_ASK.search(t) or _words(t) <= 4):
        return "bonus"
    not_arrived = bool(_NOT_ARRIVED.search(t))
    if (CODE_REQUEST.search(t) or (_CODE_WORDS.search(t) and _words(t) <= 3)) and not promo and _words(t) <= 12:
        if _CODE_WITHDRAW.search(t):
            return "code_withdrawal"
        if _CODE_LOGIN.search(t) or _CODE_DEPOSIT.search(t) or _CODE_REGISTER.search(t):
            return None  # the KB answers these (login code / SMS of the payment system / registration code)
        return "code_clarify"
    if WITHDRAW_DECLINED.search(t) and not not_arrived:
        return "withdraw_declined"
    if HOW_WITHDRAW.search(t) and not not_arrived and not (re.search(r"cash ?-?out", t, re.I)
                                                            and _BET_WORDS.search(t)):
        return "how_withdraw"
    if REGISTER.search(t) and not _REGISTER_PROBLEM.search(t) and not _CODE_LOGIN.search(t):
        return "register"
    if BALANCE.search(t):
        return "balance"
    if RECIPIENT_NUMBER.search(t) and not not_arrived:
        return "recipient_number"
    return None


# ------------------------------------------------------------------- language requests

LANGUAGE_NAMES: dict[str, tuple[str, ...]] = {
    "ar": ("arabic", "arabe", "árabe", "arab", "عربي", "عربى", "العربي", "العربية", "العربيه", "عربية", "عربيه",
           "арабск", "kiarabu"),
    "sw": ("swahili", "kiswahili", "суахили", "السواحلية", "souahéli", "swahíli"),
    "fr": ("french", "français", "francais", "французск", "فرنساوي", "الفرنسية", "فرنسي", "kifaransa", "francés"),
    "en": ("english", "anglais", "inglés", "ingles", "английск", "انجليزي", "إنجليزي", "الانجليزية", "الإنجليزية",
           "انجلش", "kiingereza"),
    "ru": ("russian", "russe", "русск", "по-русски", "روسي", "الروسية", "kirusi"),
    "es": ("spanish", "español", "espanol", "испанск", "espagnol", "الاسبانية", "الإسبانية"),
    "tr": ("turkish", "türkçe", "turkce", "турецк", "التركية", "turc"),
    "am": ("amharic", "አማርኛ", "амхарск"),
    "ky": ("kyrgyz", "кыргызча", "кыргыз", "киргизск"),
    "az": ("azerbaijani", "azərbaycan", "азербайджанск"),
    "zu": ("zulu", "isizulu", "зулу"),
    "af": ("afrikaans", "африкаанс"),
}
_LANG_VERBS = re.compile(
    r"speak|talk|write|reply|answer|respond|language|please|pls|plz|\bin\b|can you|do you|switch|"
    r"говор|пиш|отвеч|язык|на |пожалуйста|"
    r"لغ[ةه]|اللغ[ةه]|بال|اتكلم|تكلم|كلمني|ممكن|لو سمحت|من فضلك|تتكلم|تحكي|اكتب|"
    r"parl|écri|en |langue|s'il|"
    r"lugha|zungumza|ongea|tafadhali|kwa|habla|idioma|konuş|dil", re.I)
_NO_ENGLISH = re.compile(r"(?:i )?(?:do ?n'?t|dont|can'?t|cannot|do not) (?:speak|understand|know) english|"
                         r"\bno english\b|not english|مش بفهم انجليزي|مش بعرف انجليزي|ما بفهم انجليزي|"
                         r"لا (?:ا|أ)تكلم (?:ال)?(?:ا|إ)نجليزي|je ne parle pas anglais|sijui kiingereza|"
                         r"не (?:говорю|понимаю) (?:по-)?английск", re.I)
NO_ENGLISH = "?"  # the player does not speak English and did not say which language


def language_request(text: str) -> str | None:
    """"Swahili" / "Kiswahili please" / "Can you speak Swahili?" / "اللغة العربية" -> the code; "I don't speak
    English" -> NO_ENGLISH; anything else (a real question that mentions a language) -> None."""
    t = (text or "").strip().lower()
    if not t or _words(t) > 9:
        return None
    if _NO_ENGLISH.search(t):
        return NO_ENGLISH
    found = [code for code, names in LANGUAGE_NAMES.items() if any(n in t for n in names)]
    if len(found) != 1:
        return None
    code = found[0]
    rest = t
    for n in sorted(LANGUAGE_NAMES[code], key=len, reverse=True):
        rest = rest.replace(n, " ")
    rest_words = _words(rest)
    if rest_words <= 1 or _LANG_VERBS.search(t) and rest_words <= 6:
        return code
    return None


# The usual language of a country, for "I don't speak English" without a language named
COUNTRY_LANGUAGE = {
    "EG": "ar", "SA": "ar", "AE": "ar", "MA": "ar", "DZ": "ar", "TN": "ar", "IQ": "ar", "JO": "ar", "LB": "ar",
    "LY": "ar", "SD": "ar", "KW": "ar", "QA": "ar", "OM": "ar", "BH": "ar", "YE": "ar", "SY": "ar", "PS": "ar",
    "TZ": "sw", "KE": "sw", "CI": "fr", "SN": "fr", "CM": "fr", "CD": "fr", "BJ": "fr", "ML": "fr", "BF": "fr",
    "GN": "fr", "TG": "fr", "NE": "fr", "GA": "fr", "CG": "fr", "KG": "ru", "RU": "ru", "KZ": "ru", "TR": "tr",
    "AZ": "az", "ET": "am", "AR": "es", "MX": "es", "CO": "es", "PE": "es", "CL": "es", "ES": "es",
}
