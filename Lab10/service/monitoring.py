"""Request logging: one JSON line per request in logs/requests.jsonl."""
import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class RequestLogger:
    def __init__(self, path, clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()

    def log(self, **fields):
        rec = {"ts": self.clock().isoformat(timespec="milliseconds"), **fields}
        line = json.dumps(rec, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
