"""Batched, reliable delivery of job messages to the backend's callbackUrl.

Every message is first appended to an on-SSD spool (JSONL, one per job) and only then sent, in order,
from the committed offset. A network outage, a backend 5xx or even a crash of this service therefore never
loses an `item.counted`; the backlog is replayed in order when the backend is reachable again, and
duplicates (a batch that was received but whose reply was lost) are dropped by the backend using `id`.
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import httpx

log = logging.getLogger(__name__)

DEAD_LETTER_STATUS = {400, 413, 422}  # the backend will never accept this batch; keep it on disk, move on
_ingest_missing_logged = False


def utc_iso() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int((t % 1) * 1000):03d}Z"


def make_message(type_: str, **fields) -> dict:
    return {"id": str(uuid.uuid4()), "type": type_, "at": utc_iso(), **fields}


class Spool:
    def __init__(self, directory: Path):
        self.dir = directory
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "messages.jsonl"
        self.offset_path = self.dir / "offset"
        self.lock = threading.Lock()
        self.path.touch()
        self.offset = int(self.offset_path.read_text()) if self.offset_path.exists() else 0
        self._w = open(self.path, "a", encoding="utf-8")

    def append(self, msg: dict):
        line = json.dumps(msg, separators=(",", ":")) + "\n"
        with self.lock:
            self._w.write(line)
            self._w.flush()

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except FileNotFoundError:  # delivered and removed
            return self.offset

    def backlog_bytes(self) -> int:
        return self.size() - self.offset

    def read_batch(self, max_n: int) -> tuple[list[dict], int]:
        msgs, pos = [], self.offset
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self.offset)
            while len(msgs) < max_n:
                line = f.readline()
                if not line.endswith("\n"):
                    break  # partial line still being written
                pos += len(line.encode("utf-8"))
                try:
                    msgs.append(json.loads(line))
                except json.JSONDecodeError:
                    log.error("corrupt spool line skipped", extra={"spool": str(self.path)})
        return msgs, pos

    def commit(self, offset: int):
        self.offset = offset
        tmp = self.offset_path.with_suffix(".tmp")
        tmp.write_text(str(offset))
        tmp.replace(self.offset_path)

    def dead_letter(self, msgs: list[dict], reason: str):
        with open(self.dir / "deadletter.jsonl", "a", encoding="utf-8") as f:
            for m in msgs:
                f.write(json.dumps({"reason": reason, "message": m}) + "\n")

    def close(self):
        with self.lock:
            self._w.close()


class Reporter:
    """One per job. `emit()` is cheap (a buffered file append) and never touches the network."""

    def __init__(self, settings, job_id: str, callback_url: str | None, spool_dir: Path,
                 on_stop: Callable[[str], None] | None = None, dry_run_sink: Callable[[dict], None] | None = None):
        self.s = settings
        self.job_id = job_id
        self.callback_url = callback_url
        self.on_stop = on_stop
        self.dry_run_sink = dry_run_sink
        self.spool = Spool(spool_dir)
        (spool_dir / "meta.json").write_text(json.dumps({"jobId": job_id, "callbackUrl": callback_url,
                                                         "dryRun": dry_run_sink is not None}))
        self._new = threading.Event()
        self._closing = threading.Event()
        self._stopped_by_backend = False
        self.sent = 0
        self.failures = 0
        self.last_error: str | None = None
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"reporter-{job_id}")
        self.thread.start()

    def emit(self, msg: dict):
        self.spool.append(msg)
        self._new.set()

    def close(self):
        """Job finished: deliver what is left, then delete the spool (keeps retrying in the background)."""
        self._closing.set()
        self._new.set()

    def wait_drained(self, timeout: float) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            if self.spool.backlog_bytes() == 0:
                return True
            time.sleep(0.1)
        return self.spool.backlog_bytes() == 0

    # -- sender thread --
    def _post(self, client: httpx.Client, msgs: list[dict]) -> tuple[bool, bool]:
        """Returns (delivered, retryable)."""
        if self.dry_run_sink is not None:
            for m in msgs:
                self.dry_run_sink(m)
            return True, False
        body = {"deviceId": self.s.vision_device_id, "jobId": self.job_id, "sentAt": utc_iso(), "messages": msgs}
        try:
            r = client.post(self.callback_url, json=body)
        except httpx.HTTPError as e:
            self.last_error = f"network: {e}"
            return False, True
        if r.status_code == 404:  # the cloud no longer has an ingest endpoint: nothing to deliver to
            global _ingest_missing_logged
            if not _ingest_missing_logged:
                _ingest_missing_logged = True
                log.info("cloud has no ingest endpoint; job results are not sent",
                         extra={"url": self.callback_url})
            return True, False
        if r.status_code in DEAD_LETTER_STATUS:
            self.spool.dead_letter(msgs, f"HTTP {r.status_code}: {r.text[:300]}")
            log.error("batch rejected by backend, moved to dead letter",
                      extra={"jobId": self.job_id, "status": r.status_code, "body": r.text[:300]})
            return True, False
        if r.status_code >= 300:
            self.last_error = f"HTTP {r.status_code}"
            return False, True
        try:
            data = (r.json() or {}).get("data") or {}
        except ValueError:
            data = {}
        if data.get("stop") and not self._stopped_by_backend and self.on_stop:
            self._stopped_by_backend = True
            log.info("backend asked to stop job", extra={"jobId": self.job_id})
            threading.Thread(target=self.on_stop, args=(self.job_id,), daemon=True).start()
        return True, False

    def _run(self):
        backoff = 1.0
        batch_n = self.s.report_batch_size
        headers = {"X-Device-Key": self.s.vision_device_key}
        with httpx.Client(timeout=self.s.report_timeout_sec, headers=headers) as client:
            last_send = 0.0
            while True:
                backlog = self.spool.backlog_bytes()
                if backlog == 0:
                    if self._closing.is_set():
                        break
                    self._new.wait(self.s.report_interval_sec)
                    self._new.clear()
                    continue
                # Batch window: send every report_interval_sec or as soon as a full batch is waiting.
                msgs, new_offset = self.spool.read_batch(batch_n)
                wait = self.s.report_interval_sec - (time.time() - last_send)
                if len(msgs) < batch_n and wait > 0 and not self._closing.is_set():
                    self._new.wait(wait)
                    self._new.clear()
                    msgs, new_offset = self.spool.read_batch(batch_n)
                if not msgs:
                    time.sleep(0.05)
                    continue
                ok, _ = self._post(client, msgs)
                last_send = time.time()
                if ok:
                    self.spool.commit(new_offset)
                    self.sent += len(msgs)
                    if self.failures:
                        log.info("backend reachable again, spool replaying",
                                 extra={"jobId": self.job_id, "backlogBytes": self.spool.backlog_bytes()})
                    self.failures = 0
                    backoff = 1.0
                else:
                    self.failures += 1
                    if self.failures in (1, 5) or self.failures % 20 == 0:
                        log.warning("delivery failed, spooling", extra={"jobId": self.job_id, "error": self.last_error,
                                                                        "failures": self.failures, "retryIn": backoff})
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
        self.spool.close()
        if (self.spool.dir / "deadletter.jsonl").exists():
            self.spool.path.unlink(missing_ok=True)  # keep the dead letters for inspection
        else:
            shutil.rmtree(self.spool.dir, ignore_errors=True)
        log.info("reporter finished", extra={"jobId": self.job_id, "sent": self.sent})


class ReporterManager:
    def __init__(self, settings):
        self.s = settings
        self.root = settings.path("spool")
        self.reporters: dict[str, Reporter] = {}

    def create(self, job_id: str, callback_url: str | None, on_stop=None, dry_run_sink=None) -> Reporter:
        d = self.root / f"{job_id}_{int(time.time() * 1000)}"
        rep = Reporter(self.s, job_id, callback_url, d, on_stop=on_stop, dry_run_sink=dry_run_sink)
        self.reporters[d.name] = rep
        return rep

    def resume_orphans(self):
        """Spools left over from a previous run (backend was down, or a crash) are replayed on startup."""
        for d in sorted(self.root.iterdir()):
            meta = d / "meta.json"
            if not d.is_dir() or d.name in self.reporters or not meta.exists():
                continue
            m = json.loads(meta.read_text())
            if m.get("dryRun") or not m.get("callbackUrl"):
                shutil.rmtree(d, ignore_errors=True)  # dry-run output must never reach a backend
                continue
            if not (d / "messages.jsonl").exists():
                continue
            rep = Reporter(self.s, m["jobId"], m["callbackUrl"], d)
            if rep.spool.backlog_bytes():
                log.info("replaying spool from previous run", extra={"jobId": m["jobId"],
                                                                    "backlogBytes": rep.spool.backlog_bytes()})
            rep.close()
            self.reporters[d.name] = rep

    def backlog(self) -> dict:
        return {r.job_id: r.spool.backlog_bytes() for r in self.reporters.values() if r.thread.is_alive()}

    def flush_all(self, timeout: float):
        end = time.time() + timeout
        for r in list(self.reporters.values()):
            r.close()
            r.wait_drained(max(end - time.time(), 0.1))
