"""Uploads the spool to POST /edge/incidents in batches of `maxBatch`, oldest first."""
from __future__ import annotations

import base64
import logging
import threading
import time

from .edge import EdgeDenied, EdgeError, EdgeOffline

log = logging.getLogger(__name__)


class Uploader:
    def __init__(self, edge, spool, licence, upload_cfg):
        self.edge, self.spool, self.licence = edge, spool, licence
        self.upload_cfg = upload_cfg          # callable -> the config's "upload" block
        self.enabled = threading.Event()
        self.stop = threading.Event()
        self.last_upload_at: float | None = None
        self.last_error: str | None = None
        self.sent = self.duplicates = self.rejected = 0
        self._logged_reasons: set[str] = set()
        self._was_offline = False
        self._t: threading.Thread | None = None

    def start(self):
        self._t = threading.Thread(target=self._loop, daemon=True, name="uploader")
        self._t.start()

    def _loop(self):
        while not self.stop.is_set():
            n = 0
            if self._was_offline and self.edge.offline_since is None:   # another edge call got through
                self._was_offline = False
                self.spool.release()
            if self.enabled.is_set() and self.licence.is_valid():
                try:
                    n = self.run_once()
                except Exception:
                    log.exception("upload round failed")
            self.stop.wait(0.2 if n else 2.0)

    def _one_by_one(self, items: list) -> int:
        n = 0
        for it in items:
            n += self.run_once([it])
        return n

    def run_once(self, items: list | None = None) -> int:
        limit = int((self.upload_cfg() or {}).get("maxBatch") or 10)
        items = self.spool.batch(limit) if items is None else items
        if not items:
            return 0
        ids = [i["id"] for i in items]
        body = {"incidents": [{**{k: v for k, v in i.items() if k != "_snapshot"},
                               "snapshot": base64.b64encode(i["_snapshot"]).decode() if i.get("_snapshot") else None}
                              for i in items]}
        try:
            _, data, _ = self.edge.post("/incidents", body)
        except EdgeOffline as e:
            self.last_error = e.message
            self._was_offline = True
            self.spool.retry_later(ids)
            return 0
        except EdgeDenied as e:
            self.last_error = e.message   # the licence is now invalid; the engine stops, the spool is kept
            return 0
        except EdgeError as e:
            self.last_error = e.message
            if e.status in (400, 413, 422) and len(items) > 1:
                return self._one_by_one(items)   # one invalid result must not block the others
            if e.status in (400, 422):
                # the cloud says this one result is invalid: it will never be accepted, so drop it
                log.warning("cloud refused a result; dropped", extra={"status": e.status, "error": e.message,
                                                                       "id": ids[0], "event": items[0].get("eventCode"),
                                                                       "errors": str(getattr(e, "errors", ""))[:300]})
                self.spool.ack(ids)
                self.rejected += len(ids)
                return 0
            log.warning("incident batch refused; will retry", extra={"status": e.status, "error": e.message})
            self.spool.retry_later(ids)
            return 0
        data = data or {}
        accepted, dups = list(data.get("accepted") or []), list(data.get("duplicates") or [])
        rejected = list(data.get("rejected") or [])
        rejected_ids = [r.get("id") for r in rejected]
        for r in rejected:
            reason = r.get("reason") or "rejected"
            if reason not in self._logged_reasons:   # permanent: log each reason once, then drop
                self._logged_reasons.add(reason)
                log.warning("cloud rejected a result", extra={"reason": reason, "id": r.get("id")})
        done = set(accepted) | set(dups) | set(rejected_ids)
        self.spool.ack([i for i in ids if i in done])
        missing = [i for i in ids if i not in done]
        if missing:
            self.spool.retry_later(missing)
        self.sent += len(accepted)
        self.duplicates += len(dups)
        self.rejected += len(rejected_ids)
        self.last_upload_at, self.last_error = time.time(), None
        if self._was_offline:   # back online: everything that waited is due now
            self._was_offline = False
            self.spool.release()
        return len(items)

    def health(self) -> dict:
        return {"lastUploadAt": self.last_upload_at, "lastError": self.last_error, "sent": self.sent,
                "duplicates": self.duplicates, "rejected": self.rejected, **self.spool.stats()}
