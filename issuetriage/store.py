"""SQLite storage: webhook delivery idempotency + triage history."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id TEXT PRIMARY KEY,
    status      TEXT NOT NULL,
    error       TEXT,
    received_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS issues (
    repo        TEXT NOT NULL,
    number      INTEGER NOT NULL,
    title       TEXT NOT NULL,
    body        TEXT NOT NULL,
    category    TEXT,
    confidence  REAL,
    priority    TEXT,
    duplicates  TEXT,
    latency_ms  REAL,
    created_at  TEXT NOT NULL,
    PRIMARY KEY (repo, number)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str = ":memory:"):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.executescript(_SCHEMA)

    def claim_delivery(self, delivery_id: str) -> bool:
        """True if this delivery should be processed now.

        A delivery that is already processing or done is skipped. One that failed
        earlier can be claimed again, so GitHub's "redeliver" button works.
        """
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO deliveries (delivery_id, status, received_at) VALUES (?, 'processing', ?)",
                (delivery_id, _now()),
            )
            if cur.rowcount == 1:
                return True
            cur = self._db.execute(
                "UPDATE deliveries SET status='processing', error=NULL WHERE delivery_id=? AND status='error'",
                (delivery_id,),
            )
            return cur.rowcount == 1

    def finish_delivery(self, delivery_id: str, error: str | None = None) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE deliveries SET status=?, error=? WHERE delivery_id=?",
                ("error" if error else "done", error, delivery_id),
            )

    def delivery_status(self, delivery_id: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT status FROM deliveries WHERE delivery_id=?", (delivery_id,)).fetchone()
        return row["status"] if row else None

    def save_issue(self, repo, number, title, body, category, confidence, priority, duplicates, latency_ms) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO issues "
                "(repo, number, title, body, category, confidence, priority, duplicates, latency_ms, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (repo, number, title, body or "", category, confidence, priority,
                 json.dumps(duplicates), latency_ms, _now()),
            )

    def recent_issues(self, repo: str, exclude_number: int | None = None, limit: int = 500) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(
                "SELECT number, title, body FROM issues WHERE repo=? AND number != ? "
                "ORDER BY number DESC LIMIT ?",
                (repo, -1 if exclude_number is None else exclude_number, limit),
            ).fetchall()

    def get_issue(self, repo: str, number: int) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(
                "SELECT * FROM issues WHERE repo=? AND number=?", (repo, number)
            ).fetchone()
