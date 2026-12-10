"""Load check of the attachment reader (retest 2.12 / 8.12 п.2): python scripts/load_files.py DIR [CHATS] [ROUNDS]

CHATS dialogues send a file at the same moment (the files of DIR in turn), ROUNDS times. Every file is read the way
the bot reads it (MediaReader + OcrReader, the same queue of Tesseract runs and the same retry). Prints how long
each round took, the slowest file and how many files came back "unread" (the reader did not answer) or "unopened"
(the bot would say the file is broken). On a healthy server both counts are 0.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support_bot.core.llm import Media
from support_bot.privacy import MediaReader, OcrReader

MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "pdf": "application/pdf"}


class Files:
    def __init__(self, folder: Path):
        self.folder = folder

    async def get_media_bytes(self, media_id: str) -> bytes:
        return (self.folder / media_id).read_bytes()


async def main(folder: Path, chats: int, rounds: int) -> int:
    files = sorted(p.name for p in folder.iterdir() if p.suffix.lower().lstrip(".") in MIME)
    reader = MediaReader(Files(folder), OcrReader())
    bad, worst, total = 0, 0.0, 0

    async def one(name: str) -> tuple[str, str, float]:
        t0 = time.monotonic()
        seen = await reader.describe((Media(name, MIME[name.rsplit(".", 1)[1].lower()], name),))
        return name, seen[0].kind if seen else "skipped", time.monotonic() - t0

    for r in range(rounds):
        batch = [files[(r * chats + i) % len(files)] for i in range(chats)]
        t0 = time.monotonic()
        results = await asyncio.gather(*(one(n) for n in batch))
        took = time.monotonic() - t0
        failed = [(n, k) for n, k, _ in results if k in ("unread", "unopened")]
        slow = max(results, key=lambda x: x[2])
        worst = max(worst, slow[2])
        bad += len(failed)
        total += len(results)
        print(f"round {r + 1}: {chats} files at once in {took:.1f}s, slowest {slow[0]} {slow[2]:.1f}s, "
              f"not read: {failed or 0}")
    print(f"\n{total} files, not read / 'broken': {bad}, slowest file {worst:.1f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(asyncio.run(main(Path(args[0]), int(args[1]) if len(args) > 1 else 8, int(args[2]) if len(args) > 2 else 3)))
