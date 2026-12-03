"""Job manager: at most MAX_CONCURRENT_JOBS running, the rest queued; device-level alerts."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from . import telemetry
from .pipeline import JobPipeline, Services
from .licensing import NOT_LICENSED, camera_key
from .preview import PreviewChannel
from .reporter import Reporter, ReporterManager, make_message, utc_iso
from .schemas import JobRequest

log = logging.getLogger(__name__)

ACTIVE = ("queued", "running")


class JobConflict(Exception):
    pass


class JobDenied(Exception):
    """The licence does not allow this job (not licensed, camera limit, event not licensed)."""


@dataclass
class Job:
    req: JobRequest
    status: str = "queued"
    created_at: str = field(default_factory=utc_iso)
    started_at: str | None = None
    ended_at: str | None = None
    error: str | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    reporter: Reporter | None = None
    preview: PreviewChannel | None = None
    pipeline: JobPipeline | None = None
    thread: threading.Thread | None = None
    final_stats: dict | None = None

    def to_dict(self) -> dict:
        stats = self.pipeline.stats() if self.pipeline and self.status == "running" else self.final_stats
        return {"jobId": self.req.jobId, "status": self.status, "startedAt": self.started_at,
                "endedAt": self.ended_at, "error": self.error, "stats": stats}


class JobManager:
    def __init__(self, svc: Services, reporters: ReporterManager, licence=None):
        self.svc = svc
        self.licence = licence
        self.s = svc.settings
        self.reporters = reporters
        self.jobs: dict[str, Job] = {}
        self.queue: deque[str] = deque()
        self.lock = threading.RLock()
        self._closing = False
        self._monitor = threading.Thread(target=self._monitor_loop, daemon=True, name="device-monitor")
        self._monitor.start()

    # --- public API ---------------------------------------------------------------------------------
    def submit(self, req: JobRequest) -> Job:
        with self.lock:
            old = self.jobs.get(req.jobId)
            if old and old.status in ACTIVE:
                raise JobConflict(f"job {req.jobId} is already {old.status}")
            if self.licence is not None:
                denial = self.licence.check_job(req.source, self.active_cameras())
                if denial:
                    raise JobDenied(denial)
            if req.callbackUrl is None:
                req.callbackUrl = f"{self.s.backend_base}{self.s.api_prefix}/vision/ingest"
            job = Job(req)
            job.reporter = self.reporters.create(req.jobId, req.callbackUrl, on_stop=self.stop)
            self.jobs[req.jobId] = job
            self.queue.append(req.jobId)
            log.info("job queued", extra={"jobId": req.jobId, "source": req.source.type})
            self._schedule()
            return job

    def stop(self, job_id: str) -> Job | None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                self.queue.remove(job_id)
                self._set_final(job, "stopped", None)
            elif job.status == "running":
                job.stop_event.set()
            return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def running(self) -> list[str]:
        return [j for j, job in self.jobs.items() if job.status == "running"]

    def queued(self) -> list[str]:
        return list(self.queue)

    def active_cameras(self, include_queued: bool = True) -> set[str]:
        states = ACTIVE if include_queued else ("running",)
        return {camera_key(j.req.source) for j in list(self.jobs.values()) if j.status in states}

    def stop_all(self, reason: str = ""):
        """Licence became invalid: stop every queued and running job."""
        with self.lock:
            ids = [jid for jid, j in self.jobs.items() if j.status in ACTIVE]
        for jid in ids:
            log.warning("stopping job: licence not valid", extra={"jobId": jid, "reason": reason})
            self.stop(jid)

    def shutdown(self, timeout: float = 15.0):
        """Graceful: stop jobs, let them emit their final messages, flush the spools."""
        self._closing = True
        with self.lock:
            for jid in list(self.queue):
                self.stop(jid)
            threads = [j.thread for j in self.jobs.values() if j.thread and j.thread.is_alive()]
            for j in self.jobs.values():
                j.stop_event.set()
        for t in threads:
            t.join(timeout=timeout)
        self.reporters.flush_all(timeout=timeout)

    # --- internals ----------------------------------------------------------------------------------
    def _schedule(self):
        with self.lock:
            while self.queue and len(self.running()) < self.s.max_concurrent_jobs and not self._closing:
                job = self.jobs[self.queue.popleft()]
                job.status = "running"
                job.started_at = utc_iso()
                job.thread = threading.Thread(target=self._run_job, args=(job,), daemon=True,
                                              name=f"job-{job.req.jobId}")
                job.thread.start()

    def _run_job(self, job: Job):
        if self.licence is not None and not self.licence.is_valid():  # licence lost while the job was queued
            job.final_stats = None
            with self.lock:
                self._set_final(job, "failed", NOT_LICENSED)
                self._schedule()
            return
        if not self.svc.gallery.first_sync.is_set():
            self.svc.gallery.first_sync.wait(120)  # give the very first catalog sync a chance to finish
        if job.req.settings.preview:
            job.preview = PreviewChannel(self.s.preview_max_fps, self.s.preview_max_width, self.s.preview_jpeg_quality)
        job.pipeline = JobPipeline(job.req, self.svc, job.reporter, job.stop_event, preview=job.preview)
        try:
            status, error = job.pipeline.run()
        except Exception as e:  # pipeline.run handles its own errors; this is a last resort
            log.exception("job crashed", extra={"jobId": job.req.jobId})
            status, error = "failed", str(e)
        job.final_stats = job.pipeline.stats()
        with self.lock:
            self._set_final(job, status, error)
            self._schedule()

    def _set_final(self, job: Job, status: str, error: str | None):
        job.status = status
        job.error = error
        job.ended_at = utc_iso()
        job.reporter.emit(make_message("job.status", status=status, error=error))
        job.reporter.close()
        if job.preview:
            job.preview.close()
        log.info("job ended", extra={"jobId": job.req.jobId, "status": status, "error": error,
                                     "counts": (job.final_stats or {}).get("counts")})

    def _monitor_loop(self):
        while True:
            time.sleep(10)
            try:
                temp = telemetry.temp_c()
                free = telemetry.disk_free_gb(self.s.data_dir)
                for job in list(self.jobs.values()):
                    if job.status != "running" or job.pipeline is None:
                        continue
                    if temp is not None and temp >= self.s.overheat_c:
                        job.pipeline.alert("overheat", f"Device temperature {temp:.1f} °C")
                    if free < self.s.disk_low_gb:
                        job.pipeline.alert("disk_low", f"Only {free:.1f} GB free on {self.s.data_dir}")
            except Exception:
                log.exception("device monitor error")
