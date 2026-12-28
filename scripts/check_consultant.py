"""Does Consultant accept our API address, token and message formats?

docker compose exec live python scripts/check_consultant.py

Sends the same PongActivity the bot answers pings with, then one reaction of every kind to a chat that does not
exist: no real chat is touched. 403 = the format is accepted (there is no such chat), 400 = it is wrong.
Exit code 0 = everything is accepted.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_bot.app import build_consultant, setup_logging
from support_bot.consultant.client import ConsultantError
from support_bot.consultant.models import (
    BotMessage,
    BotReplyMessage,
    ButtonVariant,
    ChangeChatLanguage,
    ChatReplyMarkup,
    InvokeOperator,
    PongActivity,
    ResolveChat,
    RowVariant,
    SupportBotMessage,
)

CHAT = "000000000000000000000000"
_BUTTONS = ChatReplyMarkup(buttons=[ButtonVariant(id="a", text="Yes")])
_ROWS = ChatReplyMarkup(rows=[RowVariant(id="a", text="A longer row of the menu")])
FORMATS = {
    "ответ": BotReplyMessage(chat_id=CHAT, reply_message_id=1, text="test"),
    "ответ с кнопками": BotReplyMessage(chat_id=CHAT, reply_message_id=1, text="test", reply_markup=_BUTTONS),
    "ответ со строками": BotReplyMessage(chat_id=CHAT, reply_message_id=1, text="test", reply_markup=_ROWS),
    "простое сообщение": BotMessage(chat_id=CHAT, text="test", reply_markup=_BUTTONS),
    "заметка оператору": SupportBotMessage(chat_id=CHAT, text="test"),
    "вызов оператора": InvokeOperator(chat_id=CHAT),
    "закрытие чата": ResolveChat(chat_id=CHAT, time_seconds=0),
    "смена языка": ChangeChatLanguage(chat_id=CHAT, language_code="ru"),
}

HINTS = {
    0: "нет связи с этим адресом: проверьте CONSULTANT_API_URL и что сервер может к нему подключиться",
    401: "токен не принят: скопируйте его заново из карточки бота (CONSULTANT_BOT_TOKEN)",
    403: "доступ запрещён: проверьте, что бот включён и добавлен в проект",
    404: "нет такого адреса или бота: проверьте CONSULTANT_API_URL и токен",
    410: "бот заблокирован в Консультанте",
}


async def main() -> int:
    setup_logging()
    client = build_consultant()
    try:
        await client.send(PongActivity())
        print("OK: Консультант принял адрес и токен")
        failed = 0
        for name, reaction in FORMATS.items():
            try:
                await client.send(reaction)
                verdict = "OK"
            except ConsultantError as exc:
                verdict = "OK" if exc.status == 403 else f"ОШИБКА {exc}"
            failed += verdict != "OK"
            print(f"{name}: {verdict}")
        return 1 if failed else 0
    except ConsultantError as exc:
        print(f"ОШИБКА {exc.status or ''}: {HINTS.get(exc.status, 'неожиданный ответ')}\n{exc}")
        return 1
    finally:
        await client.aclose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
