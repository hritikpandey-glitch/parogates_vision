"""TEST STUB of the Parogates backend (the real one is Node.js/Express on another machine).

Implements only what this device calls, so the vision node can be tested end to end on the Jetson:
  GET  /api/v1/vision/catalog          from mock_backend/catalog/<productId>/product.json + media files
  GET  /uploads/catalog/...            catalog media,   GET /uploads/videos/... test videos
  POST /api/v1/vision/ingest           checks X-Device-Key, de-duplicates by message id, stores JSONL
Test controls (no auth):
  POST /mock/downtime?seconds=300      answer ingest with 503 for N seconds (spool test)
  POST /mock/stop/{jobId}              next ingest reply for that job carries data.stop = true
  GET  /mock/summary                   per-job message counts and item tallies

Run:  ./venv/bin/python -m uvicorn mock_backend.app:app --host 0.0.0.0 --port 5050
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vision.catalog import scan_catalog_dir  # noqa: E402
from vision.config import get_settings  # noqa: E402

HERE = Path(__file__).resolve().parent
CATALOG_DIR = Path(os.environ.get("MOCK_CATALOG_DIR", HERE / "catalog"))
RECEIVED = HERE / "received"
RECEIVED.mkdir(exist_ok=True)
(HERE / "videos").mkdir(exist_ok=True)
KEY = get_settings().vision_device_key

app = FastAPI(title="Parogates backend test stub")
app.mount("/uploads/catalog", StaticFiles(directory=CATALOG_DIR), name="catalog")
app.mount("/uploads/videos", StaticFiles(directory=HERE / "videos"), name="videos")

state = {"down_until": 0.0, "stop": set(), "seen": set(), "jobs": defaultdict(lambda: defaultdict(int))}


def ok(data, message="OK"):
    return {"success": True, "message": message, "data": data}


def fail(status, message):
    return JSONResponse(status_code=status, content={"success": False, "message": message, "errors": []})


@app.get("/api/v1/vision/catalog")
def catalog(x_device_key: str | None = Header(default=None)):
    if x_device_key != KEY:
        return fail(401, "invalid device key")
    return ok(scan_catalog_dir(CATALOG_DIR))


@app.post("/api/v1/vision/ingest")
async def ingest(request: Request, x_device_key: str | None = Header(default=None)):
    if x_device_key != KEY:
        return fail(401, "invalid device key")
    if time.time() < state["down_until"]:
        return fail(503, "simulated downtime")
    body = await request.json()
    job_id = str(body.get("jobId"))
    received = 0
    with open(RECEIVED / f"{job_id}.jsonl", "a") as f:
        for m in body.get("messages", []):
            if m["id"] in state["seen"]:
                continue  # duplicate delivery after a retry
            state["seen"].add(m["id"])
            received += 1
            j = state["jobs"][job_id]
            j[m["type"]] += 1
            if m["type"] == "item.counted":
                j[f"decision:{m['decision']}"] += 1
                if m.get("product"):
                    j[f"product:{m['product']['code']}"] += 1
                print(f"[ingest] job={job_id} track={m['trackId']} {m['decision']} "
                      f"{(m.get('product') or {}).get('code', '-')} sim={m['similarity']}", flush=True)
            elif m["type"] in ("alert", "job.status"):
                print(f"[ingest] job={job_id} {m['type']} {m.get('code') or m.get('status')} {m.get('message') or m.get('error') or ''}", flush=True)
            f.write(json.dumps({k: (v if k != "snapshot" or not v else f"<{len(v)} b64>") for k, v in m.items()}) + "\n")
    stop = job_id in state["stop"]
    state["stop"].discard(job_id)
    return ok({"received": received, "stop": stop})


@app.post("/mock/downtime")
def downtime(seconds: float = 300):
    state["down_until"] = time.time() + seconds
    return {"downUntil": state["down_until"]}


@app.post("/mock/stop/{job_id}")
def mock_stop(job_id: str):
    state["stop"].add(job_id)
    return {"stopRequested": job_id}


@app.get("/mock/summary")
def summary():
    return {j: dict(v) for j, v in state["jobs"].items()}
