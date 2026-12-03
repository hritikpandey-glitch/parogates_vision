"""Per-job frame loop: read -> detect -> track -> embed -> decide -> count -> emit."""
from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import telemetry
from .counting import Line, LineCrossing
from .gallery import Gallery, GalleryManager
from .reporter import Reporter, make_message, utc_iso
from .schemas import JobRequest
from .sources import RECONNECT_BACKOFF, SourceError, VideoSource, redact
from .tracking import TrackState, crop_quality, make_tracker, run_tracker

log = logging.getLogger(__name__)


@dataclass
class Services:
    settings: object
    detector: object
    embedder: object
    gallery: GalleryManager
    licensed_events: Callable[[], set[str]] | None = None   # None: no licensing (CLI); all results reported
    on_event: Callable[[JobRequest, dict], None] | None = None  # web UI event feed (item.counted, alert)


def _fit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()


class JobPipeline:
    def __init__(self, req: JobRequest, svc: Services, reporter: Reporter, stop: threading.Event,
                 preview=None, on_frame: Callable | None = None):
        self.req = req
        self.svc = svc
        self.s = svc.settings
        self.reporter = reporter
        self.stop = stop
        self.preview = preview
        self.on_frame = on_frame  # CLI: called with every annotated-frame input (writes the output video)
        cfg = req.settings
        self.conf = cfg.detector.confidence
        self.iou = cfg.detector.iou
        self.rec = cfg.recognition
        self.mode = cfg.counting.mode
        self.line = None
        self.crossing = None
        if self.mode == "line":
            l = cfg.counting.line
            self.line = (l.x1, l.y1, l.x2, l.y2)
            self.crossing = LineCrossing(Line(*self.line), cfg.counting.direction)
        self.states: dict[int, TrackState] = {}
        self.counts = {"total": 0, "accepted": 0, "rejected": 0, "byProduct": {}}
        events = svc.licensed_events() if svc.licensed_events else None
        self.report_rejected = events is None or "product_rejected" in events
        self.frames = 0
        self.fps = 0.0
        self._fps_window: deque = deque(maxlen=120)
        self._alert_last: dict[str, float] = {}
        self._low_fps_since: float | None = None
        self._last_bg_save = 0.0
        self._crop_counts: dict[int, int] = {}
        self.source: VideoSource | None = None
        self.started_wall = time.time()

    # --- helpers ------------------------------------------------------------------------------------
    def emit(self, msg: dict):
        self.reporter.emit(msg)
        if self.svc.on_event and msg.get("type") in ("item.counted", "alert"):
            try:
                self.svc.on_event(self.req, msg)
            except Exception:
                log.exception("ui event feed failed")

    def alert(self, code: str, message: str, cooldown: float | None = None):
        now = time.time()
        cd = self.s.alert_cooldown_sec if cooldown is None else cooldown
        if now - self._alert_last.get(code, 0) < cd:
            return
        self._alert_last[code] = now
        log.warning("alert", extra={"jobId": self.req.jobId, "code": code, "detail": message})
        self.emit(make_message("alert", code=code, message=message))

    def stats(self) -> dict:
        dev = telemetry.snapshot()
        return {"fps": round(self.fps, 1), "framesProcessed": self.frames, "activeTracks": len(self.states),
                "counts": {**self.counts, "byProduct": dict(self.counts["byProduct"])},
                "device": {"gpuPct": dev["gpuPct"], "tempC": dev["tempC"]}}

    def _detector_classes(self, gallery: Gallery) -> list[int] | None:
        names = self.req.settings.detector.classes
        if names is None:
            names = gallery.detector_classes
        if not names:
            return None
        ids = self.svc.detector.class_ids(names)
        return ids or None

    # --- source handling ----------------------------------------------------------------------------
    def _open_source(self):
        self.source = VideoSource(self.req.source.model_dump(), self.s, self.stop)
        self.source.prepare()
        if not self.source.is_live:
            self.source.open()
            return
        attempt = 0
        while not self.stop.is_set():
            try:
                self.source.open()
                return
            except SourceError as e:
                delay = RECONNECT_BACKOFF[min(attempt, len(RECONNECT_BACKOFF) - 1)]
                if attempt == 0:
                    self.alert("source_lost", f"RTSP stream not responding, retrying in {delay} s", cooldown=0)
                log.warning("rtsp open failed", extra={"jobId": self.req.jobId, "error": str(e), "retryIn": delay})
                attempt += 1
                self.stop.wait(delay)

    def _reconnect(self) -> bool:
        attempt = 0
        delay = RECONNECT_BACKOFF[0]
        self.alert("source_lost", f"RTSP stream not responding, retrying in {delay} s", cooldown=0)
        while not self.stop.is_set():
            delay = RECONNECT_BACKOFF[min(attempt, len(RECONNECT_BACKOFF) - 1)]
            self.stop.wait(delay)
            if self.stop.is_set():
                return False
            try:
                self.source.close()
                self.source.open()
                if self.source.read(timeout=5) is not None:
                    self.alert("source_reconnected", f"RTSP stream back after {attempt + 1} attempt(s)", cooldown=0)
                    return True
            except SourceError as e:
                log.info("rtsp reconnect failed", extra={"jobId": self.req.jobId, "error": str(e)})
            attempt += 1
        return False

    # --- main loop ----------------------------------------------------------------------------------
    def run(self) -> tuple[str, str | None]:
        """Returns (final status, error)."""
        try:
            self._open_source()
        except Exception as e:
            log.exception("source failed", extra={"jobId": self.req.jobId})
            return "failed", f"source: {e}"
        if self.stop.is_set():
            return "stopped", None
        log.info("job running", extra={"jobId": self.req.jobId, "source": redact(self.req.source.url),
                                       "backend": self.source.backend, "fps": self.source.fps})
        self.emit(make_message("job.status", status="running", error=None))
        if self.svc.gallery.current.size == 0:
            self.alert("catalog_empty", "No recognisable products in the catalog; every item will be rejected")

        max_fps = self.req.settings.maxFps
        next_due = time.time()
        last_stats = time.time()
        status, error = "completed", None
        try:
            tracker = make_tracker(self.conf, self.s.track_buffer_frames)
            while not self.stop.is_set():
                if max_fps:
                    now = time.time()
                    if next_due > now:
                        time.sleep(next_due - now)
                    next_due = max(next_due + 1.0 / max_fps, time.time() - 1.0)
                frame = self.source.read()
                if frame is None:
                    if self.source.is_live:
                        if self._reconnect():
                            continue
                    break
                self._process(frame, tracker)
                if time.time() - last_stats >= self.s.stats_interval_sec:
                    last_stats = time.time()
                    self.emit(make_message("stats", **self.stats()))
                    self._check_fps()
            if self.stop.is_set():
                status = "stopped"
            self._finish(final=status == "completed")
        except Exception as e:
            log.exception("pipeline error", extra={"jobId": self.req.jobId})
            self.alert("model_error", f"{type(e).__name__}: {e}", cooldown=0)
            status, error = "failed", f"{type(e).__name__}: {e}"
            try:
                self._finish(final=False)
            except Exception:
                log.exception("finishing after error failed")
        finally:
            self.source.close()
        self.emit(make_message("stats", **self.stats()))
        return status, error

    def _process(self, frame, tracker):
        img, fidx = frame.image, frame.index
        H, W = img.shape[:2]
        gallery = self.svc.gallery.current
        dets = self.svc.detector.detect(img, conf=min(0.1, self.conf), iou=self.iou,
                                        classes=self._detector_classes(gallery))
        obs = run_tracker(tracker, dets, instant_conf=None)
        scale = np.array([W, H, W, H], np.float32)
        to_embed: list[tuple[TrackState, np.ndarray]] = []
        for o in obs:
            st = self.states.get(o.track_id)
            if st is None:
                st = self.states[o.track_id] = TrackState(o.track_id, fidx, fidx)
            box_n = np.clip(o.xyxy / scale, 0, 1)
            st.observe(fidx, box_n, o.score, o.cls)
            st.last_time = frame.time_sec
            x1, y1, x2, y2 = o.xyxy.astype(int)
            x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, W), min(y2, H)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            q = crop_quality(o.xyxy, o.score, W, H)
            if q > st.best_crop_score or st.best_crop is None:
                crop = img[y1:y2, x1:x2]
                st.best_crop = _fit(crop, 320)
                st.best_crop_full = _fit(crop, 640)
                st.best_crop_score = max(q, st.best_crop_score)
            # Embed on growing gaps (track age 1, 3, 6, 10, ...) using good crops only. Items entering from the
            # frame edge are cut off at first; only if no good crop shows up for a long time (an item that is
            # always cut by the frame) is a partial crop used.
            if len(st.votes) < self.rec.maxVotes and st.age >= st.next_embed_at and (q > 0 or (not st.votes and st.age >= 20)):
                to_embed.append((st, img[y1:y2, x1:x2]))
            if self.crossing is not None and not st.counted:
                cx, cy = (box_n[0] + box_n[2]) / 2, (box_n[1] + box_n[3]) / 2
                if self.crossing.update(o.track_id, float(cx), float(cy)):
                    self._mark_counted(st, fidx, frame.time_sec, box_n)

        if to_embed:
            embs = self.svc.embedder.embed([c for _, c in to_embed])
            for (st, _), e in zip(to_embed, embs):
                st.add_vote(e)
                self._refresh_label(st, gallery)

        # Emit counted tracks once their decision is settled.
        for st in list(self.states.values()):
            if st.counted and not st.emitted and (len(st.votes) >= self.rec.minVotes
                                                  or fidx - st.count_frame >= self.s.count_settle_frames):
                self._emit_item(st, gallery)
        # Close tracks that have been gone longer than the tracker keeps them.
        for tid, st in list(self.states.items()):
            if fidx - st.last_frame > self.s.track_buffer_frames:
                self._close_track(st, gallery)

        self.frames += 1
        now = time.time()
        self._fps_window.append(now)
        if len(self._fps_window) >= 2:
            self.fps = (len(self._fps_window) - 1) / max(self._fps_window[-1] - self._fps_window[0], 1e-6)
        self._maybe_save_background(img, len(dets))
        want_preview = self.preview is not None and self.preview.wanted()
        if want_preview or self.on_frame is not None:
            boxes = [{"xyxy": st.last_box.tolist(), "trackId": st.track_id, "label": st.label or "...",
                      "state": getattr(st.decision, "state", "pending")}
                     for st in self.states.values() if st.last_frame == fidx]
            counts = {**self.counts, "byProductCodes": {gallery.codes.get(int(k), k): v
                                                        for k, v in self.counts["byProduct"].items()}}
            if want_preview:
                self.preview.submit(img, boxes, self.line, counts, self.fps)
            if self.on_frame is not None:
                self.on_frame(img, boxes, self.line, counts, self.fps)

    # --- decisions / counting -----------------------------------------------------------------------
    def _refresh_label(self, st: TrackState, gallery: Gallery):
        d = gallery.decide(st.votes_tensor(), self.rec.acceptThreshold)
        if d.product_id is not None:
            st.label = f"{gallery.codes.get(d.product_id, d.product_id)} {d.similarity:.2f}"
            d.state = "accepted"
        else:
            st.label = f"REJECTED {d.similarity:.2f}"
            d.state = "rejected"
        st.decision = d

    def _mark_counted(self, st: TrackState, fidx: int, tsec: float, box_n):
        st.counted = True
        st.count_frame = fidx
        st.count_time = tsec
        st.count_wall = utc_iso()
        st.count_box = box_n.copy()

    def _close_track(self, st: TrackState, gallery: Gallery):
        if self.mode == "track" and not st.counted and st.age >= self.s.track_min_frames:
            self._mark_counted(st, st.last_frame, st.last_time, st.last_box)
        if st.counted and not st.emitted:
            self._emit_item(st, gallery)
        self.states.pop(st.track_id, None)
        if self.crossing is not None:
            self.crossing.forget(st.track_id)

    def _emit_item(self, st: TrackState, gallery: Gallery):
        if not st.votes and st.best_crop_full is not None:
            st.add_vote(self.svc.embedder.embed([st.best_crop_full])[0])
        d = gallery.decide(st.votes_tensor(), self.rec.acceptThreshold)
        accepted = d.product_id is not None
        if not accepted and not self.report_rejected:
            st.emitted = True  # licence has no product_rejected event: unknown items are neither reported nor counted
            self._refresh_label(st, gallery)
            return
        snapshot = None
        if self.req.settings.snapshots and st.best_crop is not None:
            ok, buf = cv2.imencode(".jpg", st.best_crop, [cv2.IMWRITE_JPEG_QUALITY, 80])
            snapshot = base64.b64encode(buf.tobytes()).decode() if ok else None
        cls = st.detector_class
        msg = make_message(
            "item.counted",
            trackId=st.track_id, frameIndex=st.count_frame, videoTimeSec=round(st.count_time, 2),
            decision="accepted" if accepted else "rejected",
            product={"id": d.product_id, "code": gallery.codes.get(d.product_id)} if accepted else None,
            similarity=round(d.similarity, 4), topMatches=d.top_matches,
            detectorClass=self.svc.detector.names.get(cls, str(cls)), detectorConfidence=round(st.max_conf, 3),
            votes=len(st.votes), bbox=[round(float(v), 4) for v in st.count_box], snapshot=snapshot)
        msg["at"] = st.count_wall or msg["at"]
        self.emit(msg)
        st.emitted = True
        self.counts["total"] += 1
        if accepted:
            self.counts["accepted"] += 1
            key = str(d.product_id)
            self.counts["byProduct"][key] = self.counts["byProduct"].get(key, 0) + 1
            if self.s.save_crops and d.similarity >= self.s.crop_save_min_similarity:
                self._save_training_crop(d.product_id, st)
        else:
            self.counts["rejected"] += 1
        self._refresh_label(st, gallery)

    def _finish(self, final: bool):
        """End of video: close every remaining track (track mode counts them); on stop/failure only emit
        items that already crossed the line."""
        gallery = self.svc.gallery.current
        for st in list(self.states.values()):
            if final:
                self._close_track(st, gallery)
            elif st.counted and not st.emitted:
                self._emit_item(st, gallery)

    # --- side tasks ---------------------------------------------------------------------------------
    def _check_fps(self):
        target = self.req.settings.maxFps or 0
        if self.source.is_live:
            target = min(target, self.source.fps) if target else self.source.fps
        if not target:
            return
        if self.fps < 0.5 * target:
            self._low_fps_since = self._low_fps_since or time.time()
            if time.time() - self._low_fps_since >= 30:
                self.alert("low_fps", f"Processing at {self.fps:.1f} FPS, target {target:.0f} FPS")
        else:
            self._low_fps_since = None

    def _save_training_crop(self, pid: int, st: TrackState):
        d = self.s.path("crops", str(pid))
        n = self._crop_counts.get(pid)
        if n is None:
            n = sum(1 for _ in d.glob("*.jpg"))
        if n >= self.s.crop_save_max_per_product or st.best_crop_full is None:
            return
        cv2.imwrite(str(d / f"{self.req.jobId}_{st.track_id}_{int(time.time() * 1000)}.jpg"), st.best_crop_full)
        self._crop_counts[pid] = n + 1

    def _maybe_save_background(self, img: np.ndarray, n_dets: int):
        """Empty plant frames are used as render backgrounds for 3D models (keeps the newest 20)."""
        if n_dets or time.time() - self._last_bg_save < 600 or self.frames < 10:
            return
        self._last_bg_save = time.time()
        d = self.s.path("backgrounds")
        cv2.imwrite(str(d / f"{int(time.time())}_{self.req.jobId}.jpg"), _fit(img, 960))
        for old in sorted(d.glob("*.jpg"))[:-20]:
            old.unlink(missing_ok=True)
