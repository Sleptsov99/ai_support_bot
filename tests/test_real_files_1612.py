"""Manual check of the 292 real files of the testers (16.12): what the OCR rules read wrong, as OCR gives it."""
from support_bot.privacy.ocr import _amount, _clean_lines, _datetime, parse_ocr


def amount(text: str) -> str | None:
    return _amount(_clean_lines(text))


def when(text: str) -> str | None:
    return _datetime(_clean_lines(text))


# ---- the amount: not the balance, the fee, an advert, a phone number; a number is not glued to the next one

def test_balance_on_the_next_line_is_not_the_amount():
    assert amount("Kiasi Tsh10,000. Salio\njipya ni Tsh 25,386.\nAda Tsh 600. VAT TSh\n92.") == "Tsh 10,000"
    assert amount("TshO.00). Salio\nlako la M-Pesa ni\nTsh3,741.00.\nDJ7EW2WULS\nImethibitishwa.\n"
                  "Tsh3,300.00") == "Tsh3,300.00"
    assert amount("GAMING ZAMBIA. Airtel Money bal is\nZMW 42.98. TID:\nMP261010.2154.H93288.\n"
                  "Payment of ZMW 40.00 Till Number") == "ZMW 40.00"
    # a right-to-left line: the balance before its word
    assert amount("0311******534938# لديك حركة على بطاقتك\nJOD 35.493 رصيدك المتاح\n"
                  "للعميل JOD7.000 حركة تحويل الاموال بمبلغ:") == "JOD7.000"
    # Dinarak: a digit of the balance split off, the rest on the next line; the amount itself was lost
    assert amount("JO14\nالرصيد الحالي: .4\n. JOD5.000\nحركة تحويل الاموال\nبمبلغ:\nHHH3030") is None


def test_fee_and_adverts_are_not_the_amount():
    assert amount("تفاصيل المعاملة\nau> 400.00\nتكلفة المعاملة 2.00 جنيهات\n01285847540 من") == "جنيه 400.00"
    assert amount("EGP 5 & transfer\nwith EGP 1\n1000.00 EGP\nsuccessfully\ntransferred") == "1000.00 EGP"
    assert amount("Merchant Order No. TRN-590F1G16H9I8AHF084A6H5F 79GB0930F") is None  # not "0930 FCFA"


def test_number_on_the_line_after_the_word():
    assert amount("عملية تحويل أموال ناجحة بمبلغ\n300.00 لرقم\n01038353967 التحويل") == "300.00"


def test_a_phone_number_is_never_the_amount():
    assert amount("عملية تحويل أموال ناجحة بمبلغ\n01282406917 جنيه, لرقم") is None


def test_numbers_are_not_glued_together():
    assert amount("JOD 0.01 LD AVABET | x\nتم رفض إيداع بمبلغ 20.00 JOD عبر الدفع") == "20.00 JOD"  # not the header
    assert amount("Сумма\n25 000,00 KGS") == "25 000,00 KGS"
    assert amount("Payment of 2MW 30.00 Till Number 300650") == "ZMW 30.00"


def test_som_sign_and_minus():
    assert amount("Выполнен\n06.10.26 16:19\n-300,00 с\nКомиссии нет!") == "300,00 с"
    assert amount("Оплачено 2 500,00 с\nИтоговая сумма") == "2 500,00 с"
    assert amount("المبلغ\nJOD - 15.000\nالرصيد\nJOD 0.412") is not None
    assert amount("تحويل نقود - زين كاش\n1.5 -20.16 المبلغ الإجمالي\n3923595199929 رقم الحركة") == "20.16"


# ---- the date and time

def test_requests_time_in_brackets_not_the_refresh_timer():
    assert when("سحب الأموال من الحساب\n1\n00:12\n(15:48) 26.10.2026 تاريخ تقديم الطلب") == "26.10.2026 15:48"
    assert when("Withdrawal requests\nREFRESH STATUS 00:09\nDate of request 22.10.2026 (20:01)") == "22.10.2026 20:01"
    assert when("رسائل\nx\n15/10/2026 )00:58(\nتم رفض إيداع") == "15/10/2026 00:58"
    assert when("رسائل\nx\n(09:52 م) 18.10.2026") == "18.10.2026 21:52"
    assert when("رسائل\nx\n(> 12:46) 15.10.2026") == "15.10.2026 12:46"


def test_inquiry_and_other_date_formats():
    assert when("a\nb\nتاريخ وزمن الاستفسار 23/10/2026 / 02:43") == "23/10/2026 02:43"
    assert when("a\nb\nDate 05/09/2026 / 21:28") == "05/09/2026 21:28"
    assert when("a\nb\nالتاريخ 01/09/2026 | 8:03 PM") == "01/09/2026 8:03 PM"
    assert when("a\nb\nDate 10-Oct-2026 02:43:59 PM") == "10 Oct 2026 02:43:59 PM"
    assert when("a\nb\nالتاريخ/ الوقت Oct 2026, 01:52 AM 29") == "29 Oct 2026, 01:52 AM"
    assert when("Дата и время\n30 сент. 2026, 12:26") == "30 сент. 2026, 12:26"
    assert when("a\nb\nتاريخ الدفع 17 أكتوبر 2026 - 04:29:28").startswith("17 أكتوبر 2026")
    assert when("Comprobante\nde transferencia\n1/septiembre/2026 а las 14:17.").startswith("1 septiembre 2026")


# ---- the kind of the screen

def test_inquiry_page_takes_the_date_of_the_payment():
    info = parse_ocr("استفسارات الدفع\nالحالية غير نشطة\n04/09/2026 / 18:41 جديد\n21736001 / من خلال خدمة العملاء\n"
                     "المعاملة لم أتلق السحب الخاص بى\nVodafone الطريقة\nتاريخ 01/09/2026 / 16:38\n"
                     "EGP 2500,00 المبلغ")
    assert info["kind"] == "avabet_page" and info["page"] == "inquiry"
    assert info["datetime"] == "01/09/2026 16:38" and "2500" in info["amount"]


def test_inquiry_with_deposit_error_is_a_page_not_an_error():
    info = parse_ocr("avabet.tz\nQuery no. 22376498\nDeposit error\nNew\nQuery\nQuery number 22376498\n"
                     "Date and time of query 16/09/2026 / 05:42\nTransaction\nMethod Halotel\n"
                     "Transaction date and time 15/09/2026 / 20:05\nAmount 40 000,00\nCurrency TZS")
    assert info["kind"] == "avabet_page" and info["datetime"] == "15/09/2026 20:05"


def test_notifications_list_is_a_page():
    info = parse_ocr("Messages\n07.10.2026 )09:29(\nDeposit rejected in the amount of 4800.00\n"
                     "TZS via epayment (Rejected!)\nDeposit transaction in the amount of 4800.00 TZS via\n"
                     "epayment rejected by operator!\nPopular Favorites Bet slip History Menu")
    assert info["kind"] == "avabet_page" and info["page"] == "notifications"
    assert info["amount"].startswith("4800.00") and info["datetime"] == "07.10.2026 09:29"


def test_history_of_operations_is_not_a_withdrawal_request():
    info = parse_ocr("Управление счётом\nПлатежные обращения\nИстория операций\n01.09.2026\n"
                     "10:18 Запрос на вывод средств №5230170361 в размере 4175.23 KGS -4175.23 с")
    assert info["kind"] == "avabet_page" and info["page"] == "history"


def test_unpaid_top_up_in_arabic_is_a_deposit_page():
    info = parse_ocr("ava-jo.bet\nالإيداع سحب الاموال\n1856414411 إعادة تعبئة الحساب\nCliQ\n"
                     "لديك طلب شحن حساب غير مدفوع.\nJOD 4.84 :المبلغ لدفع\nCliQ 22227070 اسم البنك")
    assert info["kind"] == "avabet_page"


def test_request_created_is_a_page():
    assert parse_ocr("إعلامية\nتم إنشاء الطلب بنجاح\nموافق")["kind"] == "avabet_page"


def test_method_of_a_request_is_not_a_logo_of_the_cashier():
    info = parse_ocr("ВЫВОД СРЕДСТВ СО СЧЕТА\n1754634503\nТипы систем\nЗапросы на вывод\nОБНОВИТЬ СТАТУСЫ 00:09\n"
                     "Дата запроса 23.10.2026 (21:49)\nВыплата возможна с 23.10.2026 (21:49)\n"
                     "Способ выплаты Электронные\nСумма 2000.00 KGS\nСтатус Одобрено\nMBANK\nБАНКОВСКИЕ КАРТЫ\n"
                     "Оптима CARDS\nЭЛЕКТРОННЫЕ КОШЕЛЬКИ\nMBANK", methods=["MBank", "O!Dengi"])
    assert info["kind"] == "withdrawal_request" and info["method"] is None
    assert info["datetime"] == "23.10.2026 21:49"


def test_zain_cash_details_are_a_receipt_not_a_methods_page():
    info = parse_ocr("تفاصيل الحركة\nتحويل نقود - زين كاش\n1.5 -20.16 المبلغ الإجمالي\n3923595199929 رقم الحركة\n"
                     "00962778907541 الطرف الآخر\nOrange Money الجهة المستقبلة\n81.082 الرصيد بعد الحركة\n"
                     "تاريخ الدفع 17 أكتوبر 2026 - 04:29:28 م", methods=["Orange", "Orange Money", "Zain Cash"])
    assert info["kind"] == "payment_receipt" and info["amount"] == "20.16"


def test_report_button_under_a_successful_transfer_is_not_a_failure():
    info = parse_ocr("تمت العملية بنجاح\nإتمام الدفع\nتمت عملية الدفع الفورية الى HASAN SULTAN بنجاح\nJOD 10.300\n"
                     "حساب المستفيد ORNG-C2026102612W4167287\nحدث خطأ ما ؟ يرجى إبلاغنا\nشارك التفاصيل")
    assert info["kind"] == "payment_receipt" and info["status"] == "successful"


def test_orange_cash_sms_with_whatsapp_advert_is_a_receipt():
    info = parse_ocr("OrangeCash\nعملية تحويل أموال ناجحة بمبلغ\n300.00 لرقم\n01038353967 التحويل\n"
                     "رصيدك الحالي 1 جنيه. رقم العملية\n25000191062641\nأو تواصل معانا على الواتساب: https://\n"
                     "myo.orange.eg/O-whatsapp\nلا يمكن الرد على هذا الرمز القصير. مزيد من", methods=["Orange Cash"])
    assert info["kind"] == "payment_receipt" and info["amount"] == "300.00"


def test_rapid_boxes_become_lines():
    from support_bot.privacy.rapid import lines_from_boxes
    boxes = [([[10, 100], [80, 100], [80, 120], [10, 120]], "Frais", 0.9),
             ([[300, 102], [330, 102], [330, 118], [300, 118]], "0F", 0.6),
             ([[100, 20], [200, 20], [200, 60], [100, 60]], "-5.000F", 0.9)]
    assert lines_from_boxes(boxes) == "-5.000F\nFrais 0F"
    assert amount(lines_from_boxes(boxes)) == "5.000 FCFA"


def test_rapid_arabic_line_is_turned_to_reading_order_and_keeps_latin_and_numbers():
    from support_bot.privacy.rapid import arabic_order, lines_from_boxes, script_of
    assert arabic_order("باسحلا تاعادبا") == "ابداعات الحساب"
    assert arabic_order("مارجيليت ربع وأ support@ava.bet") == " support@ava.betأو عبر تيليجرام"
    assert script_of("تم إنشاء الطلب") == "arabic" and script_of("Вывод средств") == "cyrillic"
    assert script_of("Wave -5.000F") == "latin"
    boxes = [([[200, 10], [300, 10], [300, 30], [200, 30]], "المبلغ", 0.9),
             ([[10, 12], [90, 12], [90, 28], [10, 28]], "50 EGP", 0.9)]
    assert lines_from_boxes(boxes, rtl=True) == "المبلغ 50 EGP"


def test_orange_money_jo_date_from_the_reference():
    sms = ("تمت عملية التحويل المالي الى المحفظة\n9 بمبلغ 1 دينار بتاريخ\n06 06:24:46 PM‏ بالرقم\nالمرجعي\n"
           "OJM-PAY-202610241824465903471‏\nرصيد المحفظة المتاح هو 9.159\nدينار أردني شكراً لاستخدامك Orange Money")
    assert parse_ocr(sms)["datetime"] == "24/10/2026 18:24:46"
    split = "تمت عملية التحويل المالي\n2 دينار بتاريخ\nPM 03:37:35\nOJM-PAY-202610221‏\n53735043345437292\nOrange Money"
    assert parse_ocr(split)["datetime"].startswith("22/10/2026 15:37")


def test_an_amount_with_its_currency_after_the_verb_is_not_a_date():
    sms = "e& money\nتم تحويل مبلغ 60.00 ج.م الى\nرقم 01130232445 بنجاح.\nرسوم التحويل 1.00 جنيه."
    assert parse_ocr("CD ии Tl 8 $ © .0 2\n" + sms)["amount"] == "60.00 ج.م"


def test_avabet_notifications_misspelled_amount_word_and_rtl_amount_lines():
    page = ("AVABET\nرسائل\n15/10/2026 )00:58(\nتمرفض إيداع بمبلغ 51.00 JOD عبر الدفع الإلكتروني\n"
            "عبر الدفع الإلكتروني (نجاح)! JOD 50.00 استلام المبلغ\n9 (01:10) 13/10/2026")
    assert _amount(page.splitlines()) == "51.00 JOD"
    assert _amount(["تم إستكمال التحويل إلكتروني بملغ 1000.00 EGP"]) == "1000.00 EGP"
    assert parse_ocr("رسائل\n(> 02:14) 29.09.2026\nطلب السحب (الناجح!)\n")["datetime"] == "29.09.2026 14:14"
    assert parse_ocr("رسائل\n(so 12:56) 01.11.2026\nتم رفض إيداع EGP 300.00 عبر الدفع الإلكتروني (رفض!)")["datetime"] == "01.11.2026 00:56"


def test_lost_decimal_point_and_tiny_amounts():
    from support_bot.privacy.ocr import _lost_point, _tiny_amount
    assert _lost_point("25000 ج.م", "250.00 EGP") and not _lost_point("250.00", "25000.00")
    assert not _lost_point("200 EGP", "2.00 EGP")  # too short to tell
    assert _tiny_amount("5") and _tiny_amount("3 جنيه") and not _tiny_amount("200 EGP")


def test_both_models_read_each_box():
    from support_bot.privacy.rapid import mix_box
    # the Arabic model lost the Latin amount: it is added from the Latin reading of the same box
    assert mix_box("تم رفض إيداع بمبلغ عبر", 0.9, "X EGP 500.00 l &l! re", 0.8) == "تم رفض إيداع بمبلغ عبر EGP 500.00"
    # the single digit the Arabic model kept of "298.00" is dropped
    assert mix_box("9جنيه، لرقم", 0.9, "298.00", 0.9) == "جنيه، لرقم 298.00"
    # a box without Arabic words is the Latin reading
    assert mix_box("006 EGP", 0.7, "900 EGP", 0.95) == "900 EGP"


def test_amount_rules_from_the_last_files():
    assert _amount(["تم تحويل مبلغ", "جم الىرقم 200.00", "01156017589بنجاح"]) == "200.00"
    assert _amount(["تفاصيل الحركة", "المبلغ الإجمالي i.-5.16", "الرصيد بعد الحركة 1.331"]) == "5.16"
    assert _amount(["Orange Money", "7:50:19 AM Oct 22,2026", "5.000", "0.000", "5.000"]) == "5.000"
    # the history: the first operation, not the next line after a line with its own time
    history = ["05:31 ص تم باستخدام \"مدفوعات مبلغ", "الدفع: 3000.00 EGP اكتملت", "5 ص @ باستخدام مبلغ",
               "الدفع: 1000.00 EGP"]
    assert _amount(history) != "1000.00"
