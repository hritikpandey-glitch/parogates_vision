"""Dry run: play a recorded video through one camera's events from a config JSON and print the incidents the
device would send (one JSON line each). Nothing is uploaded or spooled.

    venv/bin/python scripts/replay.py --video clip.mp4 --config config.json [--camera cam_x] [--fps 10]
        [--start 2026-11-25T10:00:00Z] [--snapshots out_dir]

--config: a GET /edge/config answer (or just its "cameras" list, or one camera). --start sets the wall clock of
the first frame (schedules are checked against it in the config's timezone). Events not runnable here are
listed on stderr with the reason the heartbeat would give.

Runs the person/object detector + tracker + handlers like the service. Not replayed: face recognition (no
employee ids), the zoomed phone scan and the fire model, so mobile_phone_usage / fire / face events stay silent.
The service keeps running; on the Jetson this shares its GPU (expect a slower replay).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from vision.config import get_settings  # noqa: E402
from vision.detector import Detector  # noqa: E402
from vision.engine.config_sync import DEFAULT_UPLOAD  # noqa: E402
from vision.engine.core import (DETECT_CONF, TRACK_BUFFER, TRACK_NEW_CONF, Engine, draw_boxes, iso_ms,  # noqa: E402
                                trim_details)
from vision.engine.handlers import area_details  # noqa: E402
from vision.engine.handlers import EVENT_HANDLERS, CameraState, FrameCtx, Track, labels_needed, unsupported_reason  # noqa: E402
from vision.tracking import make_tracker, run_tracker  # noqa: E402


def load_camera(path: str, cam_id: str | None):
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and "cameras" in raw:
        cams, tz, upload = raw["cameras"], raw.get("timezone"), {**DEFAULT_UPLOAD, **(raw.get("upload") or {})}
    else:
        cams, tz, upload = (raw if isinstance(raw, list) else [raw]), None, dict(DEFAULT_UPLOAD)
    cam = next((c for c in cams if cam_id in (None, c.get("id"))), None)
    if cam is None:
        sys.exit(f"camera {cam_id} not in {path}")
    return cam, tz, upload


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--camera")
    ap.add_argument("--fps", type=float, default=10.0, help="frames analysed per second of video")
    ap.add_argument("--start", help="wall clock of the first frame, ISO 8601 (default: now)")
    ap.add_argument("--snapshots", help="write alert snapshots (JPEG) to this folder")
    a = ap.parse_args()

    cam, tz, upload = load_camera(a.config, a.camera)
    handlers = []
    for e in cam.get("events") or []:
        reason = unsupported_reason(e.get("code"))
        if reason is None:
            try:
                handlers.append(EVENT_HANDLERS[e["code"]](cam, e, upload, tz))
                continue
            except Exception as ex:   # noqa: BLE001
                reason = f"handler failed to start: {ex}"
        print(f"not running: {e.get('code')}: {reason}", file=sys.stderr)
    frame_handlers = [h for h in handlers if h.frame_based]
    if not frame_handlers:
        sys.exit("no frame-based event to replay")

    det = Detector(get_settings().detector_path())
    labels = labels_needed(frame_handlers)
    classes = det.class_ids(sorted(labels)) if labels else None
    tracker = make_tracker(TRACK_NEW_CONF, TRACK_BUFFER)
    tiler = SimpleNamespace(detector=det)
    start = dt.datetime.fromisoformat(a.start.replace("Z", "+00:00")).timestamp() if a.start else \
        dt.datetime.now(dt.timezone.utc).timestamp()
    snap_dir = Path(a.snapshots) if a.snapshots else None
    if snap_dir:
        snap_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(vfps / a.fps)))
    stats: dict[int, list] = {}
    online = CameraState(status="online", ever_online=True)
    n = sent = 0
    next_tick = 1.0

    def report(hd, r, t, wall, img):
        nonlocal sent
        sent += 1
        inc = {"cameraId": cam["id"], "eventCode": r.code, "occurredAt": iso_ms(r.wall or wall),
               "videoSec": round(t, 2), "confidence": round(float(r.confidence), 4),
               "value": int(r.value) if r.value is not None else None,
               "details": trim_details(area_details(hd, r.details))}
        if snap_dir and r.snapshot and hd.kind == "alert":
            p = snap_dir / f"{sent:04d}_{r.code}.jpg"
            cv2.imwrite(str(p), draw_boxes(img, r.boxes, r.zones))
            inc["snapshot"] = str(p)
        print(json.dumps(inc), flush=True)

    while True:
        ok, img = cap.read()
        if not ok:
            break
        n += 1
        if (n - 1) % step:
            continue
        t = (n - 1) / vfps
        h, w = img.shape[:2]
        dets = Engine._detect_tiled(tiler, img, classes)
        tracks = []
        for o in run_tracker(tracker, dets):
            s = stats.setdefault(o.track_id, [0.0, 0])
            s[0] += o.score
            s[1] += 1
            b = o.xyxy
            tracks.append(Track(o.track_id, det.names.get(o.cls, str(o.cls)), o.score,
                                (float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h),
                                s[0] / s[1], s[1]))
        ctx = FrameCtx(cam["id"], t, start + t, w, h, tracks, tz)
        for hd in frame_handlers:
            if not getattr(hd, "all_hours", False) and not hd.active(ctx.wall):
                continue
            for r in hd.frame(ctx):
                report(hd, r, t, ctx.wall, img)
        while t >= next_tick:      # interval counts and other timed reports (the service ticks every 1 s)
            for hd in handlers:
                if hd.active(start + next_tick):
                    for r in hd.tick(next_tick, start + next_tick, online):
                        report(hd, r, next_tick, start + next_tick, img)
            next_tick += 1.0
    print(f"done: {n} frames, {sent} incidents", file=sys.stderr)


if __name__ == "__main__":
    main()
