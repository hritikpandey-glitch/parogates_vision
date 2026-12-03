"""Durable outbox for incidents: SQLite (DATA_DIR/engine/spool.db) plus snapshot JPEGs on disk.

Every result is written here before the first upload, with its UUID, so retries never create duplicates.
Oldest first; failed batches back off. Over the caps (20,000 items or 5 GB) the oldest items of the lowest
severity are dropped first.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

SEVERITY_RANK = {"low": 0, "info": 0, "medium": 1, "high": 2, "critical": 3}
RETRY_BACKOFF = (5, 15, 60, 300, 900)


class Spool:
    def __init__(self, directory: Path, max_items: int = 20000, max_bytes: int = 5 * 1024 ** 3):
        self.dir = Path(directory)
        self.snap_dir = self.dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.max_items, self.max_bytes = max_items, max_bytes
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(self.dir / "spool.db"), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS incidents (
            id TEXT PRIMARY KEY, created REAL NOT NULL, severity INTEGER NOT NULL, payload TEXT NOT NULL,
            snapshot TEXT, bytes INTEGER NOT NULL, attempts INTEGER NOT NULL DEFAULT 0, next_at REAL NOT NULL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS ix_next ON incidents(next_at, created)")
        os.chmod(self.dir / "spool.db", 0o600)
        self.dropped = 0
        self.error: str | None = None

    def add(self, incident: dict, snapshot: bytes | None = None, severity: str = "low") -> None:
        """`incident` without its snapshot; the JPEG bytes are stored next to the database."""
        snap_path = None
        size = len(json.dumps(incident))
        if snapshot:
            snap_path = self.snap_dir / f"{incident['id']}.jpg"
            fd = os.open(snap_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(snapshot)
            size += len(snapshot)
        with self.lock:
            try:
                self.db.execute("INSERT OR IGNORE INTO incidents (id, created, severity, payload, snapshot, bytes, next_at) "
                                "VALUES (?,?,?,?,?,?,?)",
                                (incident["id"], time.time(), SEVERITY_RANK.get(severity, 0), json.dumps(incident),
                                 str(snap_path) if snap_path else None, size, 0.0))
                self.error = None
            except sqlite3.Error as e:
                self.error = str(e)
                log.error("spool write failed", extra={"error": str(e)})
                raise
            self._enforce_caps()

    def _enforce_caps(self):
        n, total = self.db.execute("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM incidents").fetchone()
        if n <= self.max_items and total <= self.max_bytes:
            return
        drop: list[str] = []
        for iid, nbytes in self.db.execute("SELECT id, bytes FROM incidents ORDER BY severity ASC, created ASC"):
            if n <= self.max_items and total <= self.max_bytes:
                break
            drop.append(iid)
            n, total = n - 1, total - nbytes
        self._delete(drop)
        self.dropped += len(drop)
        log.warning("spool over its cap: dropped oldest low-severity results", extra={"dropped": len(drop)})

    def batch(self, limit: int, now: float | None = None) -> list[dict]:
        """Oldest due items, each with its snapshot as bytes under `_snapshot`."""
        now = time.time() if now is None else now
        with self.lock:
            rows = self.db.execute("SELECT id, payload, snapshot FROM incidents WHERE next_at <= ? "
                                   "ORDER BY created ASC LIMIT ?", (now, limit)).fetchall()
        out = []
        for iid, payload, snap in rows:
            item = json.loads(payload)
            try:
                item["_snapshot"] = Path(snap).read_bytes() if snap else None
            except OSError:
                item["_snapshot"] = None
            out.append(item)
        return out

    def ack(self, ids: list[str]):
        with self.lock:
            self._delete(ids)

    def retry_later(self, ids: list[str], now: float | None = None):
        now = time.time() if now is None else now
        with self.lock:
            for iid in ids:
                row = self.db.execute("SELECT attempts FROM incidents WHERE id=?", (iid,)).fetchone()
                if row:
                    a = row[0] + 1
                    self.db.execute("UPDATE incidents SET attempts=?, next_at=? WHERE id=?",
                                    (a, now + RETRY_BACKOFF[min(a, len(RETRY_BACKOFF)) - 1], iid))

    def release(self):
        """Make everything due again (e.g. the network came back)."""
        with self.lock:
            self.db.execute("UPDATE incidents SET next_at=0")

    def _delete(self, ids: list[str]):
        for iid in ids:
            row = self.db.execute("SELECT snapshot FROM incidents WHERE id=?", (iid,)).fetchone()
            if row and row[0]:
                Path(row[0]).unlink(missing_ok=True)
            self.db.execute("DELETE FROM incidents WHERE id=?", (iid,))

    def stats(self) -> dict:
        with self.lock:
            n, total = self.db.execute("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM incidents").fetchone()
            oldest = self.db.execute("SELECT MIN(created) FROM incidents").fetchone()[0]
        return {"items": n, "bytes": total, "oldestAgeSec": int(time.time() - oldest) if oldest else None,
                "dropped": self.dropped, "error": self.error}
