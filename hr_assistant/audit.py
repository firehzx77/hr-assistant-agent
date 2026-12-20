"""审计日志：每次工具调用（谁、何时、问了什么、调了什么、结果如何）追加写入 JSONL。"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parent / "logs" / "audit.jsonl"


class AuditLogger:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.getenv("HR_AUDIT_LOG", str(DEFAULT_AUDIT_PATH)))
        self._lock = threading.Lock()

    def log(self, event: dict) -> dict:
        record = {"ts": datetime.now().astimezone().isoformat(timespec="seconds"), **event}
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        return record
