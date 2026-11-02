"""Response cache keyed on (model, prompt_version, prompt_hash), stored in SQLite.

Makes eval reruns and the demo free and repeatable. Invalid model outputs are cached too,
so a rerun reproduces the same retry path.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def prompt_hash(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache ("
                " model TEXT NOT NULL, prompt_version TEXT NOT NULL, prompt_hash TEXT NOT NULL,"
                " provider TEXT NOT NULL, response_json TEXT NOT NULL, created_at TEXT NOT NULL,"
                " PRIMARY KEY (model, prompt_version, prompt_hash))"
            )

    def get(self, model: str, prompt_version: str, phash: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT provider, response_json FROM llm_cache"
                " WHERE model = ? AND prompt_version = ? AND prompt_hash = ?",
                (model, prompt_version, phash),
            ).fetchone()
        if row is None:
            return None
        return {"provider": row[0], **json.loads(row[1])}

    def set(
        self, model: str, prompt_version: str, phash: str, provider: str, response: dict[str, Any]
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    model,
                    prompt_version,
                    phash,
                    provider,
                    json.dumps(response, ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                ),
            )

    def close(self) -> None:
        self._conn.close()
