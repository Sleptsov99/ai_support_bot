"""Stress run of the attachment reader on scripts/make_hard_screens.py output: python scripts/run_hard_screens.py DIR

Reads every file the way the bot does (MediaReader + OcrReader, or the local VL model if LOCAL_LLM_URL is set) and
compares the result with cases.json. Prints a Markdown table and writes DIR/report.md.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from support_bot.core.llm import Media  # noqa: E402
from support_bot.privacy import MediaReader, OcrReader  # noqa: E402
from support_bot.privacy.local_model import LocalModel  # noqa: E402

MIME = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp", "gif": "image/gif", "pdf": "application/pdf",
        "heic": "image/heic"}
NOT_RECEIPT = {"photo", "document", "other", "chat_screenshot", "ussd_window", "sms_draft", "avabet_page",
               "error_screen", "unopened"}


class Files:
    def __init__(self, folder: Path):
        self.folder = folder

    async def get_media_bytes(self, media_id: str) -> bytes:
        return (self.folder / media_id).read_bytes()


def check(expect: dict, kind: str, fields: dict) -> list[str]:
    want = expect["kind"]
    problems = []
    if want == "not_receipt":
        ok = kind in NOT_RECEIPT
    elif want == "not_receipt_or_unreadable":
        ok = kind in ("photo", "document", "other", "unopened")
    else:
        ok = kind == want
    if not ok:
        problems.append(f"kind {kind} != {want}")
    for key, value in expect.items():
        if key == "kind":
            continue
        got = fields.get(key)
        if value is None:
            if got:
                problems.append(f"{key} {got!r} should be empty")
        elif not got or (re.sub(r"\D", "", str(value)) not in re.sub(r"\D", "", str(got))
                         if re.search(r"\d", str(value)) else str(value).lower() not in str(got).lower()):
            problems.append(f"{key} {got!r} != {value!r}")
    return problems


async def main(folder: Path) -> None:
    cases = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    local = LocalModel.from_env() or OcrReader()
    reader = MediaReader(Files(folder), local)
    rows, passed = [], 0
    for c in cases:
        ext = c["file"].rsplit(".", 1)[1]
        t0 = time.monotonic()
        seen = await reader.describe((Media(c["file"], MIME.get(ext, "application/octet-stream"), c["file"]),))
        dt = time.monotonic() - t0
        kind = seen[0].kind if seen else "skipped"
        fields = seen[0].fields if seen else {}
        problems = check(c["expect"], kind, fields)
        passed += not problems
        got = ", ".join(f"{k}={v}" for k, v in fields.items() if k in ("method", "amount", "datetime", "status",
                                                                       "direction"))
        rows.append(f"| {'✅' if not problems else '❌'} | {c['file']} | {c['note']} | {kind}"
                    f"{' (' + got + ')' if got else ''} | {'; '.join(problems)} | {dt:.1f}s |")
    hold = [c for c, r in zip(cases, rows) if c.get("holdout")]
    hold_ok = sum(1 for c, r in zip(cases, rows) if c.get("holdout") and r.startswith("| ✅"))
    head = (f"Reader: {type(local).__name__}. Passed {passed} of {len(cases)}"
            + (f" (holdout, made after the rules: {hold_ok} of {len(hold)})" if hold else "") + ".\n\n"
            "| | file | case | read as | problem | time |\n|---|---|---|---|---|---|")
    report = head + "\n" + "\n".join(rows) + "\n"
    (folder / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/hard_screens")))
