"""Does Consultant accept our API address and token?  docker compose exec live python scripts/check_consultant.py

Sends the same PongActivity the bot answers pings with: it does not touch any chat. Exit code 0 = accepted.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from support_bot.app import build_consultant, setup_logging
from support_bot.consultant.client import ConsultantError
from support_bot.consultant.models import PongActivity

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
    except ConsultantError as exc:
        print(f"ОШИБКА {exc.status or ''}: {HINTS.get(exc.status, 'неожиданный ответ')}\n{exc}")
        return 1
    finally:
        await client.aclose()
    print("OK: Консультант принял адрес и токен")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
