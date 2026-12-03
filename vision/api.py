"""Device HTTP API (contract section 3.2). Every endpoint requires `X-Device-Key`.
GET /health is LAN-only without a key (setup_api.build_engine_router)."""
from __future__ import annotations

import asyncio
import secrets
import time

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import telemetry
from .config import VERSION
from .jobs import JobConflict, JobDenied
from .schemas import JobRequest

BOUNDARY = "frame"


def install_error_handlers(app: FastAPI):
    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        errors = []
        for e in exc.errors():
            loc = [str(x) for x in e.get("loc", ()) if x not in ("body",)]
            msg = e.get("msg", "invalid").removeprefix("Value error, ")
            errors.append({"field": ".".join(loc) or "body", "message": msg})
        return JSONResponse(status_code=400, content={"message": "Invalid request body", "errors": errors})

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"message": exc.detail})


def mjpeg_response(job, request: Request) -> StreamingResponse:
    if job.preview is None:
        raise HTTPException(status_code=404, detail="preview is disabled for this job")
    ch = job.preview

    async def frames():
        last = -1
        idle_since = time.time()
        while not await request.is_disconnected():
            ch.latest()  # marks the channel as watched
            if ch.seq != last and ch.jpeg is not None:
                last = ch.seq
                idle_since = time.time()
                data = ch.jpeg
                yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                       .encode() + data + b"\r\n")
            elif job.status not in ("queued", "running") and time.time() - idle_since > 2:
                break
            await asyncio.sleep(0.03)

    return StreamingResponse(frames(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                             headers={"Cache-Control": "no-store"})


def health_payload(state) -> dict:
    s = state.settings
    return {
        "status": "ok" if state.gallery.last_error is None else "degraded",
        "deviceId": s.vision_device_id,
        "version": VERSION,
        "device": telemetry.snapshot(),
        "models": state.models,
        "catalog": state.gallery.health(),
        "jobs": {"running": state.jobs.running(), "queued": state.jobs.queued()},
        "spoolBacklogBytes": state.reporters.backlog(),
        "processRamMb": telemetry.process_rss_mb(),
        "diskFreeGb": telemetry.disk_free_gb(s.data_dir),
        "license": state.licence.health(len(state.jobs.active_cameras(include_queued=False))),
        "engine": state.engine.health(),
        "config": state.config_sync.health(),
        "uploads": state.uploader.health(),
        "cloud": state.cloud.health(),
        "liveView": state.live.health(),
    }


def build_router(state) -> APIRouter:
    """`state` exposes settings, gallery (GalleryManager), jobs (JobManager), reporters, models."""
    s = state.settings

    def require_key(x_device_key: str | None = Header(default=None)):
        if not x_device_key or not secrets.compare_digest(x_device_key, s.vision_device_key):
            raise HTTPException(status_code=401, detail="invalid or missing X-Device-Key")

    r = APIRouter(dependencies=[Depends(require_key)])

    def job_or_404(job_id: str):
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        return job

    @r.post("/catalog/sync", status_code=202)
    def catalog_sync():
        state.gallery.request_sync()
        return {"status": "syncing"}

    @r.post("/jobs", status_code=201)
    def create_job(req: JobRequest):
        try:
            job = state.jobs.submit(req)
        except JobDenied as e:
            raise HTTPException(status_code=403, detail=str(e))
        except JobConflict as e:
            raise HTTPException(status_code=409, detail=str(e))
        return {"jobId": job.req.jobId, "status": "queued"}  # contract: accepted into the queue

    @r.get("/jobs/{job_id}")
    def get_job(job_id: str):
        return job_or_404(job_id).to_dict()

    @r.post("/jobs/{job_id}/stop")
    def stop_job(job_id: str):
        job = state.jobs.stop(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        return {"jobId": job_id, "status": "stopped"}

    @r.get("/jobs/{job_id}/preview.jpg")
    def preview_jpg(job_id: str):
        job = job_or_404(job_id)
        jpeg = job.preview.latest() if job.preview else None
        if jpeg is None:
            raise HTTPException(status_code=404, detail="no preview frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @r.get("/jobs/{job_id}/preview.mjpg")
    async def preview_mjpg(job_id: str, request: Request):
        return mjpeg_response(job_or_404(job_id), request)

    return r
