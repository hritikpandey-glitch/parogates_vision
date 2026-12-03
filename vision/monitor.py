"""Rolling history of device and pipeline metrics for the web UI dashboard (in memory, not persisted)."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import psutil

from . import telemetry

log = logging.getLogger(__name__)


def job_counts(job) -> tuple[dict, float, int]:
    """(counts, fps, activeTracks) of one job without the device snapshot that `pipeline.stats()` takes."""
    p = job.pipeline
    if p is not None and job.status == "running":
        return p.counts, p.fps, len(p.states)
    st = job.final_stats or {}
    return st.get("counts") or {}, 0.0, 0


class HistorySampler:
    def __init__(self, settings, jobs):
        self.s = settings
        self.jobs = jobs
        self.points: deque[dict] = deque(maxlen=max(int(settings.ui_history_seconds / settings.ui_sample_sec), 10))
        self.started_at = time.time()
        self._t = threading.Thread(target=self._run, daemon=True, name="ui-history")
        self._t.start()

    def totals(self) -> dict:
        total = {"total": 0, "accepted": 0, "rejected": 0, "byProduct": {}, "fps": 0.0, "activeTracks": 0}
        for job in list(self.jobs.jobs.values()):
            counts, fps, tracks = job_counts(job)
            for k in ("total", "accepted", "rejected"):
                total[k] += counts.get(k, 0)
            for pid, n in list((counts.get("byProduct") or {}).items()):  # copy: the job thread mutates it
                total["byProduct"][pid] = total["byProduct"].get(pid, 0) + n
            total["fps"] += fps
            total["activeTracks"] += tracks
        total["fps"] = round(total["fps"], 1)
        return total

    def _run(self):
        while True:
            try:
                vm = psutil.virtual_memory()
                t = self.totals()
                self.points.append({
                    "t": int(time.time() * 1000),
                    "cpuPct": psutil.cpu_percent(interval=None),
                    "gpuPct": telemetry.sampler().value(),
                    "ramUsedMb": int((vm.total - vm.available) / 1024 / 1024),
                    "tempC": telemetry.temp_c(),
                    "fps": t["fps"],
                    "activeTracks": t["activeTracks"],
                    "running": len(self.jobs.running()),
                    "total": t["total"], "accepted": t["accepted"], "rejected": t["rejected"],
                })
            except Exception:
                log.exception("ui history sample failed")
            time.sleep(self.s.ui_sample_sec)


class EventLog:
    """Recent pipeline events (counted items, alerts) for the web UI; snapshots are dropped."""

    def __init__(self, maxlen: int = 2000):
        self.items: deque[dict] = deque(maxlen=maxlen)
        self.seq = 0
        self.lock = threading.Lock()

    def record(self, req, msg: dict):
        src = req.source
        ev = {"jobId": req.jobId, "cameraId": src.cameraId, "sourceType": src.type, "at": msg.get("at")}
        if msg["type"] == "item.counted":
            product = msg.get("product") or {}
            ev |= {"kind": "item", "decision": msg.get("decision"), "productId": product.get("id"),
                   "productCode": product.get("code"), "similarity": msg.get("similarity"),
                   "detectorClass": msg.get("detectorClass"), "confidence": msg.get("detectorConfidence")}
        else:
            ev |= {"kind": "alert", "code": msg.get("code"), "message": msg.get("message")}
        with self.lock:
            self.seq += 1
            self.items.append({"seq": self.seq, **ev})

    def since(self, seq: int, limit: int = 1000) -> list[dict]:
        with self.lock:
            out = [e for e in self.items if e["seq"] > seq]
        return out[-limit:]
