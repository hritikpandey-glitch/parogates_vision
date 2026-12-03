"""Local web UI API under /ui/api (dashboard data). Licensing lives on /setup (setup_api.py).
Unless UI_REMOTE_ACCESS=true it only answers requests from this machine."""
from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque

import psutil
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .api import health_payload, mjpeg_response
from .config import VERSION
from .monitor import job_counts

LOOPBACK = {"127.0.0.1", "::1", "localhost"}
LOG_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}


def mask_url(url: str) -> str:
    return re.sub(r"//[^/@\s]+@", "//***@", url)  # rtsp://user:pass@cam -> rtsp://***@cam


def job_view(job) -> dict:
    counts, fps, tracks = job_counts(job)
    st = job.req.settings
    frames = job.pipeline.frames if job.pipeline else (job.final_stats or {}).get("framesProcessed", 0)
    return {
        "jobId": job.req.jobId, "status": job.status, "error": job.error,
        "createdAt": job.created_at, "startedAt": job.started_at, "endedAt": job.ended_at,
        "source": {"type": job.req.source.type, "url": mask_url(job.req.source.url),
                   "cameraId": job.req.source.cameraId},
        "countingMode": st.counting.mode, "acceptThreshold": st.recognition.acceptThreshold,
        "preview": job.preview is not None and job.status == "running",
        "fps": round(fps, 1), "activeTracks": tracks, "framesProcessed": frames,
        "counts": {"total": counts.get("total", 0), "accepted": counts.get("accepted", 0),
                   "rejected": counts.get("rejected", 0), "byProduct": dict(counts.get("byProduct") or {})},
    }


def tail_logs(path, limit: int, min_level: int) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(f.tell() - 512 * 1024, 0))
        lines = f.read().decode("utf-8", "replace").splitlines()
    out: deque[dict] = deque(maxlen=limit)
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if LOG_LEVELS.get(rec.get("level"), 20) < min_level:
            continue
        rec.pop("exc", None)
        rec.pop("color_message", None)
        out.append(rec)
    return list(reversed(out))


def connection_view(state) -> dict:
    """Cloud/licence summary in the shape the dashboard uses."""
    v = state.licence.view()
    org = v["organization"] or {}
    return {
        "connected": v["state"] != "unlicensed", "licensed": v["licensed"], "state": v["state"],
        "cloudUrl": v["cloudUrl"], "companyName": org.get("name"), "deviceId": v["deviceId"],
        "cloudReachable": False if v["state"] == "grace" else True if v["lastVerifiedAt"] else None,
        "lastSyncAt": v["lastVerifiedAt"], "lastError": v["lastError"], "hasLogo": v["hasLogo"],
        "expiresAt": (v["license"] or {}).get("expiresAt"), "maxCameras": (v["license"] or {}).get("maxCameras"),
        "graceEndsAt": v["graceEndsAt"],
    }


def licence_summary(state) -> dict:
    """Licensed event types (with names) and camera usage for the Events / Cameras pages."""
    v = state.licence.view()
    return {"events": v["events"], "industries": v.get("industries") or [],
            "maxCameras": (v["license"] or {}).get("maxCameras") or 0,
            "camerasInUse": len(state.jobs.active_cameras(include_queued=False)),
            "issuedAt": (v["license"] or {}).get("issuedAt"), "organization": v["organization"],
            "nextCheckAt": v["nextCheckAt"], "lastAttemptAt": v["lastAttemptAt"]}


def engine_view(state, result_seq: int) -> dict:
    """Cloud-configured cameras and AI events running on this device, for the industry pages."""
    e = state.engine
    h = e.health()
    results = [r for r in list(e.results) if r["seq"] > result_seq][-500:]
    if e.result_seq < result_seq:   # service restarted: the client starts over
        results = list(e.results)[-500:]
    return {"running": h["running"], "suspendedReason": h["suspendedReason"], "cameras": h["cameras"],
            "unsupported": h["unsupportedEvents"], "office": e.office_state(), "results": results,
            "resultSeq": e.result_seq, "detector": h["models"]["detector"], "timezone": h["timezone"],
            "liveView": e.live_health(), "portalWatching": sorted(e.cloud_watched), "claude": e.claude_view()}


def build_ui_router(state) -> APIRouter:
    s = state.settings

    def local_only(request: Request):
        host = request.client.host if request.client else ""
        if not s.ui_remote_access and host not in LOOPBACK:
            raise HTTPException(status_code=403, detail="The device UI is only available on this device "
                                                        "(set UI_REMOTE_ACCESS=true to allow the network)")

    r = APIRouter(prefix="/ui/api", dependencies=[Depends(local_only)])

    @r.get("/status")
    def status():
        return {**connection_view(state), "version": VERSION}

    @r.post("/catalog/sync", status_code=202)
    def catalog_sync():
        state.gallery.request_sync()
        return {"status": "syncing"}

    @r.get("/dashboard")
    def dashboard(since: int = 0, eventSeq: int = 0, resultSeq: int = 0):
        totals = state.history.totals()
        g = state.gallery
        recognisable = set(g.current.product_ids)
        products = [{"id": p.id, "code": p.code, "name": p.name, "category": p.category, "sku": p.sku,
                     "recognisable": p.id in recognisable, "count": totals["byProduct"].get(str(p.id), 0)}
                    for p in (g.catalog.products if g.catalog else [])]
        jobs = sorted((job_view(j) for j in list(state.jobs.jobs.values())),
                      key=lambda j: j["createdAt"] or "", reverse=True)
        return {
            "connection": connection_view(state),
            "health": health_payload(state),
            "totals": {k: v for k, v in totals.items() if k != "byProduct"},
            "products": products,
            "jobs": jobs,
            "history": [p for p in list(state.history.points) if p["t"] > since],
            "events": state.events.since(eventSeq),
            "eventSeq": state.events.seq,  # lower than the client's cursor = service restarted
            "licence": licence_summary(state),
            "engine": engine_view(state, resultSeq),
            "sampleSec": s.ui_sample_sec,
            "uptimeSec": int(time.time() - state.history.started_at),
            "limits": {"ramTotalMb": int(psutil.virtual_memory().total / 1024 / 1024),
                       "maxConcurrentJobs": s.max_concurrent_jobs, "overheatC": s.overheat_c,
                       "diskLowGb": s.disk_low_gb},
        }

    @r.get("/logs")
    def logs(limit: int = 100, level: str = "INFO"):
        return tail_logs(s.data_dir / "logs" / "vision.log", min(max(limit, 1), 500),
                         LOG_LEVELS.get(level.upper(), 20))

    @r.get("/engine/cameras/{camera_id}/live.mjpg")
    async def engine_live(camera_id: str, request: Request):
        """Live view of a configured camera with the AI drawn on each frame (same drawing as the portal)."""
        if not state.engine.touch_local(camera_id):
            raise HTTPException(status_code=404, detail="camera is not running on this device")

        async def frames():
            last = -1
            while not await request.is_disconnected():
                state.engine.touch_local(camera_id)
                seq, jpeg = state.engine.live_jpeg(camera_id)
                if jpeg is not None and seq != last:
                    last = seq
                    yield (f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode()
                           + jpeg + b"\r\n")
                await asyncio.sleep(0.01)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @r.get("/engine/snapshots/{seq}.jpg")
    def engine_snapshot(seq: int):
        jpeg = state.engine.snapshots.get(seq)
        if jpeg is None:
            raise HTTPException(status_code=404, detail="snapshot no longer kept on the device")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @r.get("/jobs/{job_id}/preview.mjpg")
    async def preview(job_id: str, request: Request):
        job = state.jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"job {job_id} not found")
        return mjpeg_response(job, request)

    return r
