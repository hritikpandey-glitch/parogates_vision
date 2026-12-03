"""Quick runs without the HTTP API.

    python -m vision.run --source conveyor.mp4 --line 0.5,0,0.5,1 --dry-run
    python -m vision.run --source "https://youtu.be/..." --mode track --dry-run --catalog-dir mock_backend/catalog
    python -m vision.run --source rtsp://user:pass@192.168.1.22:554/stream1 --line 0,0.6,1,0.6

--dry-run prints every message as a JSON line instead of posting it to the backend. An annotated video is
written to DATA_DIR/outputs/ unless --no-video.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

import cv2

from .catalog import CatalogClient, LocalCatalogClient
from .config import get_settings
from .detector import Detector
from .embedder import Embedder
from .gallery import GalleryBuilder, GalleryManager
from .logutil import setup_logging
from .pipeline import JobPipeline, Services
from .preview import draw
from .reporter import ReporterManager, make_message
from .schemas import JobRequest


def guess_type(src: str) -> str:
    if src.lower().startswith(("rtsp://", "rtsps://")):
        return "rtsp"
    if re.search(r"(youtube\.com|youtu\.be)/", src):
        return "youtube"
    if src.lower().startswith(("http://", "https://")):
        return "http"
    return "file"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file path, rtsp:// URL, YouTube link or http(s) URL")
    ap.add_argument("--type", choices=["rtsp", "file", "youtube", "http"], help="override source type detection")
    ap.add_argument("--line", help="counting line x1,y1,x2,y2 (normalised). Omit for --mode track")
    ap.add_argument("--mode", choices=["line", "track"])
    ap.add_argument("--direction", default="any", choices=["any", "positive", "negative"])
    ap.add_argument("--threshold", type=float, help="acceptThreshold (default from .env)")
    ap.add_argument("--min-votes", type=int, default=3)
    ap.add_argument("--max-votes", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.35, help="detector confidence")
    ap.add_argument("--classes", help="comma-separated COCO classes to keep (default: from catalog)")
    ap.add_argument("--max-fps", type=float)
    ap.add_argument("--dry-run", action="store_true", help="print messages instead of posting them")
    ap.add_argument("--catalog-dir", help="build the gallery from a local catalog folder instead of the backend")
    ap.add_argument("--output", help="annotated video path (default DATA_DIR/outputs/<name>_annotated.mp4)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--print-snapshots", action="store_true", help="print full base64 snapshots in dry-run")
    ap.add_argument("--job-id", default=f"cli-{int(time.time())}")
    ap.add_argument("--quiet", action="store_true", help="dry-run: print only item.counted and alerts")
    args = ap.parse_args(argv)

    # stdout carries only the JSON messages; library chatter (Ultralytics, TensorRT) goes to stderr.
    json_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    s = get_settings()
    setup_logging(s.path("logs"), s.log_level, filename="cli.log", stdout=False)
    mode = args.mode or ("line" if args.line else "track")
    line = None
    if mode == "line":
        if not args.line:
            ap.error("--line is required for --mode line")
        x1, y1, x2, y2 = (float(v) for v in args.line.split(","))
        line = {"x1": x1, "y1": y1, "x2": x2, "y2": y2}
    src_type = args.type or guess_type(args.source)
    source_url = str(Path(args.source).resolve()) if src_type == "file" and Path(args.source).exists() else args.source
    req = JobRequest.model_validate({
        "jobId": args.job_id,
        "source": {"type": src_type, "url": source_url},
        "settings": {
            "detector": {"confidence": args.conf, "iou": 0.5,
                         "classes": args.classes.split(",") if args.classes else None},
            "recognition": {"acceptThreshold": args.threshold if args.threshold is not None else s.default_accept_threshold,
                            "minVotes": args.min_votes, "maxVotes": max(args.max_votes, args.min_votes)},
            "counting": {"mode": mode, "line": line, "direction": args.direction},
            "maxFps": args.max_fps, "snapshots": True, "preview": False,
        },
        "callbackUrl": f"{s.backend_base}{s.api_prefix}/vision/ingest",
    })

    t0 = time.time()
    detector = Detector(s.detector_path(), s.detector_imgsz)
    embedder = Embedder(s.embedder_path(), s.color_weight)
    client = LocalCatalogClient(Path(args.catalog_dir)) if args.catalog_dir else CatalogClient(s)
    gm = GalleryManager(s, client, GalleryBuilder(s, detector, embedder))
    gm.sync_once(force=True)
    g = gm.current
    print(f"# models ready, gallery v{g.version}: {len(g.product_ids)} products, {g.size} vectors, "
          f"skipped={g.skipped}, detector classes={g.detector_classes or 'all'} ({time.time() - t0:.1f}s)",
          file=sys.stderr)
    if gm.last_error:
        print(f"# catalog error: {gm.last_error}", file=sys.stderr)

    out_lock = threading.Lock()

    def sink(msg: dict):
        if args.quiet and msg["type"] not in ("item.counted", "alert", "job.status"):
            return
        m = dict(msg)
        if m.get("snapshot") and not args.print_snapshots:
            m["snapshot"] = f"<{len(m['snapshot'])} b64 chars>"
        with out_lock:
            print(json.dumps(m), file=json_out, flush=True)

    reporters = ReporterManager(s)
    reporter = reporters.create(req.jobId, req.callbackUrl, dry_run_sink=sink if args.dry_run else None)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    writer = {"w": None, "path": None}

    def on_frame(img, boxes, line_, counts, fps):
        ann = draw(img, boxes, line_, counts, fps, max_width=1280)
        if writer["w"] is None:
            name = Path(args.source).stem if src_type == "file" else req.jobId
            path = Path(args.output) if args.output else s.path("outputs") / f"{name}_annotated.mp4"
            fps_out = pipe.source.fps if pipe.source and pipe.source.fps else 25
            writer["w"] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps_out,
                                          (ann.shape[1], ann.shape[0]))
            writer["path"] = path
        writer["w"].write(ann)

    svc = Services(s, detector, embedder, gm)
    pipe = JobPipeline(req, svc, reporter, stop, preview=None, on_frame=None if args.no_video else on_frame)
    t1 = time.time()
    status, error = pipe.run()
    elapsed = time.time() - t1
    reporter.emit(make_message("job.status", status=status, error=error))
    reporter.close()
    reporter.wait_drained(30)
    if writer["w"] is not None:
        writer["w"].release()
    st = pipe.stats()
    print(f"# {status}{' (' + error + ')' if error else ''}: {st['framesProcessed']} frames in {elapsed:.1f}s "
          f"({st['framesProcessed'] / max(elapsed, 1e-6):.1f} FPS avg), counts={json.dumps(st['counts'])}"
          + (f", video={writer['path']}" if writer["path"] else ""), file=sys.stderr)
    return 0 if status in ("completed", "stopped") else 1


if __name__ == "__main__":
    sys.exit(main())
