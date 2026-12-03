"""The Engine: runs the cameras and events of the effective config and turns results into spooled incidents.

Threads: one decoder per camera (streams.py); one inference loop sharing the detector across cameras in
round-robin, each camera at most at its own fps; a 1 s tick for interval counts, levels, camera health,
device events and licence supervision. An exception in one camera or handler is logged, shown in /health and
skipped: it never stops the others.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import logging
import queue
import threading
import os
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ..detector import Detections
from ..tracking import make_tracker, run_tracker
from .pose import phone_touched
from .claude_vision import VERIFY_CODES
from .config_sync import apply_stream_overrides, diff, effective_config
from .geometry import _xy
from .handlers import _clock
from .handlers import ZoneVisits, area_details
from .handlers import (EVENT_HANDLERS, CameraState, FrameCtx, Result, Track, labels_needed, model_for,
                       set_face_ready, set_fire_ready, unsupported_reason)
from .identity import IdentityTracker, LostRegistry
from .overlay import ALERT_SHOW_SEC
from .streams import CameraStream, mask_url

log = logging.getLogger(__name__)

DETECT_CONF = 0.15        # low detections feed ByteTrack's second association; handlers apply minConfidence
TRACK_BUFFER = 30         # frames a lost track is kept
FORGET_AFTER = 90         # frames after which handlers drop a vanished track's state
MAX_DETAILS_BYTES = 4096
CHAIR_MIN_CONF = 0.45
CHAIR_MAP_ID = 900000       # track ids of chairs drawn from Claude's chair map
SURVEY_SEC = 10.0
COLLECT_MAX_NEGATIVE = 5000  # office "no phone" training crops kept (phone crops are all kept)
SIT_CONFIRM_SEC = 3.0       # a person on a chair this long has sat down
LEAVE_CONFIRM_SEC = 2.0     # a chair free this long has been left; the timer starts from the moment they got up
TILE_MIN_WIDTH = 1280       # wider frames are analysed as two zoomed halves
TRACK_NEW_CONF = 0.4        # a new track starts at this confidence (half-hidden seated people score 0.4-0.5)           # zoomed full-resolution survey (far chairs, half-hidden people)
CHAIR_MAX_ASPECT = 2.0
CHAIR_MAX_COLOURED = 0.35   # share of strongly coloured pixels (S > 120, V > 110)
# cameras running any of these recognise employees (their AI ID goes on every event about them)
FACE_CAMERA_CODES = {"employee_attendance", "unknown_person_detected", "desk_working_time", "away_from_desk",
                     "mobile_phone_usage", "office_grouping", "head_count"}
AUDIT_CODES = {"head_count", "mobile_phone_usage", "desk_working_time", "away_from_desk", "office_grouping"}
SNAPSHOTS_KEPT = 60
PHONE_SCAN_EVERY = 1.0      # seconds between zoomed phone scans of the same person
POSE_MODEL = "yolo11n-pose.engine"
PHONE_CLS_MODEL = "phone_use_cls.engine"
CLS_WITH_PHONE = 0.60       # a phone seen near the person + classifier this sure -> in use (hands may be hidden)
CLS_ALONE = 0.92            # classifier alone (phone itself not visible)
CLS_VETO = 0.10             # a weak "phone" next to a hand, but the person clearly isn't using one
STILL_SEC = 6.0             # a phone that hasn't moved at all this long lies on the desk, hand beside it or not
STILL_FRAC = 0.12           # 'not moved at all': centre within this fraction of the phone's size (detector jitter)
RESTING_SEC = 8.0           # a phone lying still this long (seen once without a hand on it) rests on the desk
PHONE_RESCAN_EVERY = 0.15   # ... while a phone was seen near them (confirms within a fraction of a second)
PHONE_SCANS_PER_SEC = 4     # per camera (each scan is a zoomed detector pass: GPU time shared with detection)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _covered(box, people: list, share: float = 0.25) -> bool:
    """Someone is sitting on the chair: a person's box covers at least `share` of it, or the person is right
    above it (their box spans >= 40% of the chair's width) and reaches down to the chair's top edge - a seated
    person's box often ends at the desk, above the seat."""
    cw, ch = box[2] - box[0], box[3] - box[1]
    area = max(cw * ch, 1e-6)
    for p in people:
        ix = max(0.0, min(box[2], p[2]) - max(box[0], p[0]))
        iy = max(0.0, min(box[3], p[3]) - max(box[1], p[1]))
        if ix * iy / area >= share:
            return True
        if ix >= 0.4 * cw and p[3] >= box[1] - 0.15 * ch and p[1] < box[1]:
            return True
    return False


def _chair_box_ok(img, box, conf: float) -> bool:
    """Really a chair (normalised box): not a desk divider panel, monitor back or shelf edge. At most
    CHAIR_MAX_ASPECT times wider than tall, CHAIR_MIN_CONF, and not mostly one strong colour."""
    h, w = img.shape[:2]
    x1, y1 = max(0, int(box[0] * w)), max(0, int(box[1] * h))
    x2, y2 = min(w, int(box[2] * w)), min(h, int(box[3] * h))
    bw, bh = x2 - x1, y2 - y1
    if conf < CHAIR_MIN_CONF or bw <= 4 or bh <= 4 or bw / bh > CHAIR_MAX_ASPECT:
        return False
    hsv = cv2.cvtColor(cv2.resize(img[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 1] > 120) & (hsv[..., 2] > 110)).mean()) <= CHAIR_MAX_COLOURED


def _nms_indices(xy: np.ndarray, conf: np.ndarray, cls: np.ndarray, thr: float = 0.5) -> list[int]:
    """Class-wise merge of the two halves' detections: an object cut by the tile border appears twice (or as a
    partial box inside the full one); keep the most confident."""
    order = np.argsort(-conf)
    kept: list[int] = []
    for i in order:
        b = xy[i]
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        dup = False
        for k in kept:
            if cls[k] != cls[i]:
                continue
            c = xy[k]
            inter = max(0.0, min(b[2], c[2]) - max(b[0], c[0])) * max(0.0, min(b[3], c[3]) - max(b[1], c[1]))
            union = area + (c[2] - c[0]) * (c[3] - c[1]) - inter
            if inter / union >= thr or inter >= 0.7 * area:
                dup = True
                break
        if not dup:
            kept.append(int(i))
    return kept


def _nms(dets: list, thr: float = 0.45) -> list:
    """Overlapping tile detections of the same object -> one (the most confident; a box mostly inside a kept one
    is a partial view of it)."""
    kept = []
    for box, conf in sorted(dets, key=lambda d: -d[1]):
        inside = any(max(0.0, min(box[2], k[2]) - max(box[0], k[0])) * max(0.0, min(box[3], k[3]) - max(box[1], k[1]))
                     >= 0.7 * (box[2] - box[0]) * (box[3] - box[1]) for k, _ in kept)
        if not inside and all(_iou(box, k) < thr for k, _ in kept):
            kept.append((box, conf))
    return kept


def iso_ms(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(ts * 1000) % 1000:03d}Z"


def fit(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def encode_jpeg(img: np.ndarray, max_side: int, max_kb: int, quality: int = 85) -> bytes:
    img = fit(img, max_side)
    while True:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        data = buf.tobytes() if ok else b""
        if len(data) <= max_kb * 1024 or quality <= 35:
            if len(data) > max_kb * 1024:   # still too big: shrink the picture
                return encode_jpeg(img, int(max(img.shape[:2]) * 0.75), max_kb, 70)
            return data
        quality -= 10


def draw_boxes(img: np.ndarray, boxes, zones=()) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    t = max(2, int(round(max(h, w) / 500)))
    for z in zones or ():
        pts = np.array([[int(_xy(p)[0] * w), int(_xy(p)[1] * h)] for p in z], np.int32)
        if len(pts) >= 3:
            cv2.polylines(out, [pts], True, (0, 200, 255), t)
    for box, label in boxes:
        x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), t)
        if label:
            cv2.putText(out, str(label), (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 255), t)
    return out


def image_stats(img: np.ndarray, ref: np.ndarray | None) -> tuple[dict, np.ndarray]:
    small = fit(img, 320)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    g = gray.astype(np.float32)
    change = float(np.mean(np.abs(g - ref))) if ref is not None and ref.shape == g.shape else 0.0
    ref = g if ref is None or ref.shape != g.shape else ref * 0.98 + g * 0.02   # slow background model
    return {"sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
            "brightness": round(float(g.mean()), 1), "contrast": round(float(g.std()), 1),
            "sceneChange": round(change, 1)}, ref


def trim_details(d: dict) -> dict:
    s = json.dumps(d, default=str)
    if len(s) <= MAX_DETAILS_BYTES:
        return json.loads(s)
    d = {k: (v[:20] if isinstance(v, list) else v) for k, v in d.items()}
    s = json.dumps(d, default=str)
    return json.loads(s) if len(s) <= MAX_DETAILS_BYTES else {"truncated": True}


class CameraRuntime:
    def __init__(self, cam: dict, upload: dict, timezone: str | None, max_fps: float, face_factory=None):
        self.cfg = cam
        self.face_factory = face_factory   # cam cfg -> IdentityTracker (None: no employee recognition)
        self.id = cam["id"]
        self.state = CameraState()
        self.stream: CameraStream | None = None
        self.max_fps = max_fps
        self.handlers = []
        self.unsupported: list[dict] = []
        self.errors: dict[str, str] = {}
        self.build(upload, timezone)
        self.last_seq = -1
        self.next_due = 0.0
        self.eff_fps = self.target_fps
        self.processed = 0
        self.dropped = 0
        self._fps_t, self._fps_n, self.fps = time.monotonic(), 0, 0.0
        self.ref = None
        self.frame_idx = 0
        self.tracks: dict[int, dict] = {}   # id -> {sum, n, last}
        self.live_k = 0                     # frames since live view started (detector stride counter)
        self.live_stride = 1                # watched: run the detector on every n-th frame
        self.infer_ms = 0.0
        self.state_lock = threading.RLock()  # tracker + handler state: detection thread vs live pump
        self.det_wall: float | None = None   # frame time of the latest detection
        self.det_dt = 0.1                    # seconds between detections (EMA): Kalman steps per second
        self.live_det: tuple | None = None   # (frame seq, tracks, infer ms) of the latest detection
        self.alert: tuple[str, float] | None = None   # (event name, show until) for the live red border

    def build(self, upload: dict, timezone: str | None):
        self.handlers, self.unsupported = [], []
        for ev in self.cfg.get("events") or []:
            code = ev.get("code")
            reason = unsupported_reason(code)
            if reason:
                self.unsupported.append({"camera": self.id, "event": code, "reason": reason, "model": model_for(code)})
                continue
            try:
                self.handlers.append(EVENT_HANDLERS[code](self.cfg, ev, upload, timezone))
            except Exception as e:
                log.exception("handler could not start", extra={"camera": self.id, "event": code})
                self.unsupported.append({"camera": self.id, "event": code, "reason": f"handler failed to start: {e}"})
        ZoneVisits.prune(self.id, [h.visits for h in self.handlers if getattr(h, "visits", None) is not None])
        for u in self.unsupported:   # build() runs once per config version: logged once each
            log.warning("event not running", extra={"camera": self.id, "event": u["event"], "reason": u["reason"]})
        self.frame_handlers = [h for h in self.handlers if h.frame_based]
        self.labels = labels_needed(self.frame_handlers)
        self.phone_scan = any(getattr(h, "phone_scan", False) for h in self.frame_handlers)
        self.fire_scan = any(getattr(h, "fire_scan", False) for h in self.frame_handlers)
        self.fire_at = 0.0                      # last whole-frame fire / smoke check
        self.fire_last: list = []               # its detections (shown until the next check)
        self.scan_at: dict[int, float] = {}     # person track -> last zoomed phone scan
        self.scan_budget: list[float] = []       # times of recent scans (rate cap)
        self.phone_stats = {"scans": 0, "hits": 0, "touched": 0, "poseChecks": 0}
        self.last_tracks: list = []             # tracks of the latest analysed frame (Claude results map onto them)
        self.chair_ok: dict[int, tuple[bool, int]] = {}   # chair track -> (really a chair, frame it was checked)
        self.chair_map: list[dict] = []          # chairs from the Claude scene check: {box, occupied}
        self.chair_map_until = 0.0
        self.survey: dict | None = None          # zoomed survey: {"people": [(box, conf)], "chairs": [...], "at"}
        self.chair_states: list[dict] = []       # chairs kept across frames (Engine._update_chairs)
        self.chair_seq = 0
        self.phone_near: dict[int, float] = {}   # person -> last time a phone was found near them
        self.phone_recent: deque = deque(maxlen=15)   # last phone checks, shown in /health for tuning
        self.resting: list[dict] = []           # phones lying still on desks (see Engine._resting_phone)
        self.phone_pos: dict[int, tuple] = {}     # person -> last phone position (fallback without pose)
        self.tracker = make_tracker(TRACK_NEW_CONF, TRACK_BUFFER)
        self.tracks = {}
        codes = {h.code for h in self.handlers}
        # track ids restart with the new tracker, so identities restart too
        self.faces = self.face_factory(self.cfg) if self.face_factory and codes & FACE_CAMERA_CODES else None
        self.face_input = None                  # (frame, tracks, wall) of the latest analysed frame
        rate = self.cfg.get("frameRate")
        self.target_fps = min(float(rate), self.max_fps) if rate else self.max_fps

    def needs_detector(self) -> bool:
        return bool(self.frame_handlers)

    def needs_stats(self) -> bool:
        return any(not h.frame_based and h.models == ("health",) for h in self.handlers)

    def count_fps(self):
        self.processed += 1
        self._fps_n += 1
        now = time.monotonic()
        if now - self._fps_t >= 2.0:
            self.fps = round(self._fps_n / (now - self._fps_t), 1)
            self._fps_t, self._fps_n = now, 0


FIRE_MODEL = "fire_smoke.engine"
FIRE_SCAN_EVERY = 0.5       # s between whole-frame fire / smoke checks per camera
FIRE_CONF = 0.25            # model floor; the event's minConfidence (default 0.45) decides

PHONE_LOOKALIKES = ("cup", "bottle", "remote", "mouse", "book")   # objects the detector confuses with a phone


def _drop_lookalikes(dets, phone_id: list):
    """Phone detections only, without those that are really a mug, bottle, remote, mouse or notebook (the same
    object also detected as that, about as confidently)."""
    from ..detector import Detections
    if len(dets) == 0:
        return dets
    is_phone = np.isin(dets.cls.astype(int), phone_id)
    others = [(b, c) for b, c, p in zip(dets.xyxy, dets.conf, is_phone) if not p]
    keep = []
    for i in np.flatnonzero(is_phone):
        b, c = dets.xyxy[i], dets.conf[i]
        if not any(_iou(tuple(b), tuple(o)) > 0.3 and oc >= 0.8 * c for o, oc in others):
            keep.append(i)
    keep = np.asarray(keep, dtype=int)
    return Detections(dets.xyxy[keep], dets.conf[keep], dets.cls[keep])


PHONE_MOVE_FRAC = 0.15   # a phone "moved" between two checks of its holder: its centre shifted this much of its size


def _phone_moved(rt, tid: int, box) -> bool:
    """Did the phone near this person move since their last phone check (within 3 s)? Remembers its position."""
    now = time.monotonic()
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    size = max(box[2] - box[0], box[3] - box[1], 1e-4)
    prev = rt.phone_pos.get(tid)
    rt.phone_pos[tid] = (cx, cy, now)
    if prev is None or len(prev) < 3 or now - prev[2] > 3.0:
        return False
    return ((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2) ** 0.5 > PHONE_MOVE_FRAC * size


PHONE_DEBUG_DIR = os.environ.get("PHONE_DEBUG_DIR")   # tuning only: saves annotated phone-scan crops (on device)


def _phone_debug(cam, tid, crop, b, kp, touched, how, conf, p_use):
    if not PHONE_DEBUG_DIR:
        return
    try:
        import cv2
        d = Path(PHONE_DEBUG_DIR)
        d.mkdir(parents=True, exist_ok=True)
        files = sorted(d.glob("*.jpg"))
        for f in files[:-300]:
            f.unlink()
        im = crop.copy()
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0) if touched else (0, 0, 255), 2)
        if kp is not None:
            for i in (0, 3, 4, 9, 10):
                if kp[i][2] >= 0.3:
                    cv2.circle(im, (int(kp[i][0]), int(kp[i][1])), 5, (255, 0, 255) if i >= 9 else (255, 255, 0), -1)
        name = f"{time.strftime('%H%M%S')}_{cam[-4:]}_{tid}_{'T' if touched else 'F'}_{int(conf * 100)}_{how.replace(' ', '-')[:20]}.jpg"
        cv2.imwrite(str(d / name), im)
    except Exception:
        log.exception("phone debug dump failed")


class Engine:
    def __init__(self, settings, licence, detector, spool, max_fps: float = 8.0):
        self.s = settings
        self.licence = licence
        self.detector = detector
        self.spool = spool
        self.max_fps = max_fps
        self.cams: dict[str, CameraRuntime] = {}
        self.eff: dict | None = None
        self.raw: dict | None = None
        self.lock = threading.RLock()
        self.running = False
        self.suspended_reason: str | None = None
        self.recent: deque[dict] = deque(maxlen=20)
        self.infer_ms = 0.0
        self.infer_count = 0
        self._infer_t, self._infer_n, self.infer_fps = time.monotonic(), 0, 0.0
        self.detector_errors = 0
        self.detector_error: str | None = None
        self.pose = None                    # pose.PoseModel (phone in hand), loaded when a camera needs it
        self.phone_cls = None               # phone_cls.PhoneClassifier ("person using a phone"), same
        self._pose_tried = False
        self.device_monitor = None          # health.DeviceMonitor, set by the wiring
        self.edge = None                    # EdgeClient, for live view uploads (set by the wiring)
        self.claude = None                  # claude_vision.ClaudeVision when ANTHROPIC_API_KEY is set (wiring)
        self.claude_queue: queue.Queue = queue.Queue(maxsize=20)
        self.claude_verdicts: deque = deque(maxlen=30)
        self.claude_counts = {"confirmed": 0, "rejected": 0}
        self.claude_audits: dict[str, dict] = {}
        self.face_models = None             # face_models.FaceModels (SCRFD + ArcFace + OSNet), loaded at start
        self.fire_model = None              # FastYolo fire / smoke model (DATA_DIR/models/fire), loaded at start
        self.face_gallery = None            # face_gallery.FaceGallery (set by the wiring)
        self.face_worker = None
        self.face_registry = LostRegistry()
        self.person_registry = None         # person_registry.PersonRegistry: auto per_ IDs (set by the wiring)
        self.watched: dict = {}             # camera id -> live.LiveSink
        self.cloud_watched: set[str] = set()    # cameras the portal is watching
        self.local_viewers: dict[str, float] = {}   # camera id -> last time the local dashboard pulled a frame
        self.stream_cfg: dict = {}
        self.live_fps = 30.0
        self.results: deque[dict] = deque(maxlen=5000)   # every result, for the local dashboard
        self.result_seq = 0
        self.snapshots: dict[int, bytes] = {}             # result seq -> snapshot JPEG (last SNAPSHOTS_KEPT)
        self.wake = threading.Event()
        self.stop_event = threading.Event()
        self._started = False

    # --- lifecycle ------------------------------------------------------------------------------------
    def start(self):
        if self._started:
            return
        self._started = True
        # many camera / live threads each call OpenCV: 2 internal threads per call avoids oversubscribing
        # the 6 cores (which made drawing ~4x slower than measured alone)
        cv2.setNumThreads(2)
        self._load_faces()
        self._load_fire()
        threading.Thread(target=self._infer_loop, daemon=True, name="engine-infer").start()
        threading.Thread(target=self._tick_loop, daemon=True, name="engine-tick").start()
        if self.claude is not None:
            threading.Thread(target=self._claude_verify_loop, daemon=True, name="claude-verify").start()
            threading.Thread(target=self._claude_audit_loop, daemon=True, name="claude-audit").start()

    def apply(self, raw: dict):
        """Apply a (new) cloud config without restarting: start / stop / reload only what changed."""
        with self.lock:
            self.raw = raw
            if self.face_gallery is not None:
                self.face_gallery.notify(((raw or {}).get("faces") or {}).get("version"))
            if not self.licence.is_valid():
                return
            eff = effective_config(raw, self.licence.payload())
            for o in apply_stream_overrides(eff, Path(getattr(self.s, "data_dir", ".")) / "engine"
                                            / "stream_overrides.json"):
                log.warning("camera address overridden on this device (update it in the portal)", extra=o)
            for d in eff.get("dropped") or []:
                log.warning("config entry dropped by the licence", extra=d)
            self._reverify_for(sorted({d["event"] for d in eff.get("dropped") or [] if d.get("event")}),
                               eff.get("version"))
            tz_changed = (self.eff or {}).get("timezone") != eff.get("timezone") or \
                (self.eff or {}).get("upload") != eff.get("upload")
            ch = diff(self.eff if self.running else None, eff)
            new = {c["id"]: c for c in eff["cameras"]}
            for cid in ch["removed"]:
                self._stop_camera(cid)
            for cid in ch["urlChanged"]:
                self._stop_camera(cid)
            for cid in ch["urlChanged"] + ch["added"]:
                try:
                    self._start_camera(new[cid], eff)
                except Exception:  # one bad camera must not keep the others from starting
                    log.exception("camera could not start", extra={"camera": cid})
            for cid in ch["rulesChanged"] + ([c for c in new if c in self.cams and c not in ch["urlChanged"]
                                                and c not in ch["added"]] if tz_changed else []):
                rt = self.cams.get(cid)
                if rt:
                    rt.cfg = new[cid]
                    rt.build(eff["upload"], eff.get("timezone"))
            self.eff = eff
            self.running = True
            self.suspended_reason = None
            log.info("config applied", extra={"version": eff.get("version"), "cameras": len(self.cams), **{
                k: len(v) for k, v in ch.items()}})

    def _reverify_for(self, codes: list, version):
        """The config has events the device's licence copy lacks: refresh the licence once (per config version
        and set of codes); if it now includes more events, the config is applied again."""
        if not codes or not hasattr(self.licence, "verify_now"):
            return
        done = self.__dict__.setdefault("_reverified", set())
        key = (version, tuple(codes))
        if key in done:
            return
        done.add(key)

        def run():
            before = set((self.licence.payload() or {}).get("events") or [])
            try:
                outcome = self.licence.verify_now()
            except Exception:
                log.exception("licence re-verify failed")
                return
            after = set((self.licence.payload() or {}).get("events") or [])
            log.info("licence re-verified for unlicensed config events", extra={"events": codes, "outcome": outcome,
                                                                                "added": sorted(after - before)})
            if after - before and self.raw is not None:
                self.apply(self.raw)
        threading.Thread(target=run, daemon=True, name="licence-reverify").start()

    def suspend(self, reason: str):
        """Licence no longer valid: stop every stream now (the spool and config cache are kept)."""
        with self.lock:
            if not self.running and not self.cams:
                return
            for cid in list(self.cams):
                self._stop_camera(cid)
            self.running = False
            self.suspended_reason = reason
        log.warning("engine stopped", extra={"reason": reason})

    def _load_fire(self):
        """Fire / smoke model (DATA_DIR/models/fire/fire_smoke.engine: YOLO, classes 'fire' and 'smoke')."""
        from ..detector import FastYolo
        path = Path(getattr(self.s, "data_dir", ".")) / "models" / "fire" / FIRE_MODEL
        if not path.exists():
            log.warning("fire model missing: fire / smoke events are off", extra={"model": str(path)})
            return
        try:
            self.fire_model = FastYolo(path)
            self.fire_lock = threading.Lock()
            set_fire_ready(True)
            log.info("fire model loaded", extra={"model": str(path), "classes": self.fire_model.names})
        except Exception:
            log.exception("fire model failed to load: fire / smoke events are off")

    def _fire_scan(self, rt, img) -> list:
        """Whole-frame fire / smoke check, every FIRE_SCAN_EVERY s per camera. Wide frames are checked as two
        overlapping halves (each fills the model's input), so a small flame is still a few dozen pixels."""
        now = time.monotonic()
        if now - rt.fire_at < FIRE_SCAN_EVERY:
            return list(rt.fire_last)
        rt.fire_at = now
        h, w = img.shape[:2]
        parts = [(0, img)] if w <= TILE_MIN_WIDTH else [(0, img[:, :int(w * 0.55)]), (w - int(w * 0.55), img[:, w - int(w * 0.55):])]
        out = []
        with self.fire_lock:
            for x0, part in parts:
                d = self.fire_model(part, FIRE_CONF, 0.5, None, 50)
                for b, c, k in zip(d.xyxy, d.conf, d.cls):
                    label = self.fire_model.names.get(int(k), str(int(k))).lower()
                    out.append(Track(0, label, float(c), ((x0 + float(b[0])) / w, float(b[1]) / h,
                                                          (x0 + float(b[2])) / w, float(b[3]) / h), float(c), 1))
        rt.fire_last = out
        rt.fire_stats = getattr(rt, "fire_stats", {"checks": 0, "hits": 0})
        rt.fire_stats["checks"] += 1
        rt.fire_stats["hits"] += int(bool(out))
        return out

    def _load_faces(self):
        """Employee recognition: face models (TensorRT engines in DATA_DIR/models/face) + the face list sync."""
        from .face_models import FaceModels
        d = Path(getattr(self.s, "data_dir", ".")) / "models" / "face"
        if self.face_gallery is None:
            return
        self.face_gallery.load()
        if FaceModels.available(d):
            try:
                self.face_models = FaceModels(d)
                self.face_gallery.models = self.face_models
                set_face_ready(True)
            except Exception:
                log.exception("face models failed to load: employee recognition is off")
        else:
            log.warning("face models missing: employee recognition is off", extra={"dir": str(d)})
        self.face_gallery.start()
        reg = self.person_registry
        if reg is not None:
            reg.load()
            self.face_gallery.on_list = reg.apply_face_list
            reg.start()
        if self.face_models is not None:
            from .face_worker import FaceWorker
            self.face_worker = FaceWorker(self, self.face_models, self.face_gallery, reg)
            self.face_worker.start()

    def _identity_for(self, cam: dict):
        if self.face_models is None or self.face_gallery is None:
            return None
        g = self.face_gallery
        return IdentityTracker(cam["id"], (cam.get("floor") or "").strip().lower() or None, self.face_registry,
                               people=g.person)

    def _load_pose(self):
        """Pose model for the phone-in-hand check, only when a camera runs phone usage (loaded once)."""
        if self._pose_tried:
            return
        self._pose_tried = True
        cls_path = Path(getattr(self.s, "data_dir", ".")) / "models" / PHONE_CLS_MODEL
        if cls_path.exists():
            try:
                from .phone_cls import PhoneClassifier
                self.phone_cls = PhoneClassifier(cls_path)
            except Exception:
                log.exception("phone-use classifier failed to load")
        path = Path(getattr(self.s, "data_dir", ".")) / "models" / POSE_MODEL
        if not path.exists():
            log.warning("pose model missing: phone use falls back to 'phone moved'", extra={"model": str(path)})
            return
        try:
            from .pose import PoseModel
            self.pose = PoseModel(path)
        except Exception:
            log.exception("pose model failed to load: phone use falls back to 'phone moved'")

    def _start_camera(self, cam: dict, eff: dict):
        rt = CameraRuntime(cam, eff["upload"], eff.get("timezone"), self.max_fps, face_factory=self._identity_for)
        if rt.phone_scan:
            self._load_pose()
        url = cam.get("streamUrl")
        if url:
            rt.stream = CameraStream(cam["id"], url, use_substream=getattr(self.s, "engine_use_substream", True),
                                     prefer_main=getattr(self.s, "engine_prefer_main_stream", False),
                                     on_frame=self.wake.set).start()
        else:
            rt.state.status, rt.state.message = "error", "No stream URL configured"
        self.cams[cam["id"]] = rt
        log.info("camera started", extra={"camera": cam["id"], "cameraName": cam.get("name"), "url": mask_url(url or ""),
                                          "events": [e["code"] for e in cam.get("events") or []]})

    def _stop_camera(self, cid: str):
        self._unwatch(cid)
        rt = self.cams.pop(cid, None)
        if rt and rt.stream:
            threading.Thread(target=rt.stream.stop, daemon=True).start()  # never block the caller on a stuck camera

    # --- inference loop -----------------------------------------------------------------------------
    def _infer_loop(self):
        while not self.stop_event.is_set():
            self.wake.wait(0.02)          # a decoder signals every new frame: no polling delay
            self.wake.clear()
            with self.lock:
                cams = sorted(self.cams.values(), key=lambda r: (r.id not in self.watched, r.next_due))
            now = time.monotonic()
            for rt in cams:
                sink = self.watched.get(rt.id)
                if rt.stream is None or (sink is None and now < rt.next_due):
                    continue
                seq, img, at, wall = rt.stream.latest()
                if img is None or seq == rt.last_seq:
                    continue
                if rt.last_seq >= 0 and seq - rt.last_seq > 1:
                    rt.dropped += seq - rt.last_seq - 1
                rt.last_seq = seq
                if sink is None:
                    rt.next_due = max(rt.next_due + 1.0 / rt.eff_fps, now) if rt.eff_fps > 0 else now + 1
                try:
                    tracks, infer_ms = self._process(rt, img, wall)
                    rt.live_det = (seq, tracks, infer_ms)   # the live pump shows exactly these on frame `seq`
                except Exception as e:
                    rt.errors["engine"] = str(e)
                    log.exception("frame processing failed", extra={"camera": rt.id})

    def _live_pump(self, rt, sink):
        """One thread per watched camera: every decoded frame goes to the live view at the camera's own rate
        (up to 30 fps), independent of how long detection takes. A frame the detector analysed shows its detected
        boxes; frames in between show the tracker's Kalman prediction for that moment. Detection and all event
        logic keep running on the newest frames in the inference loop."""
        last = -1
        while self.watched.get(rt.id) is sink and not sink.stop_event.is_set() and not self.stop_event.is_set():
            s = rt.stream
            if s is None:
                time.sleep(0.05)
                continue
            seq, img, at, wall = s.latest()
            if img is None or seq == last:
                time.sleep(0.003)
                continue
            last = seq
            try:
                det = rt.live_det
                with rt.state_lock:
                    if det is not None and det[0] == seq:
                        tracks, ms = det[1], det[2]
                    elif rt.needs_detector() and rt.det_wall is not None:
                        frac = min(2.0, max(0.0, (wall - rt.det_wall) / max(rt.det_dt, 1e-3)))
                        tracks, ms = self._predict(rt, img, frac), None
                    else:
                        tracks, ms = [], None
                    frame = self._live_frame(rt, img, wall, tracks, ms, seq)
                sink.offer(frame)
            except Exception as e:
                rt.errors["live"] = str(e)
                log.exception("live frame failed", extra={"camera": rt.id})
                time.sleep(0.05)

    def _detect_tiled(self, img, classes):
        """Wide frames are analysed as two overlapping halves (each fills the detector's 640 px input, so people
        are ~1.8x larger than in one whole-frame pass: far and half-hidden people are found), then merged per
        class. Narrow frames (<= TILE_MIN_WIDTH) are analysed whole."""
        h, w = img.shape[:2]
        if w <= TILE_MIN_WIDTH:
            return self.detector.detect(img, conf=DETECT_CONF, classes=classes)
        tw = int(w * 0.55)
        parts = []
        for x0 in (0, w - tw):
            d = self.detector.detect(img[:, x0:x0 + tw], conf=DETECT_CONF, classes=classes)
            if len(d):
                xy = d.xyxy.copy()
                xy[:, [0, 2]] += x0
                parts.append(Detections(xy, d.conf, d.cls))
        if not parts:
            return Detections.empty()
        xy = np.concatenate([p.xyxy for p in parts])
        conf = np.concatenate([p.conf for p in parts])
        cls = np.concatenate([p.cls for p in parts])
        keep = _nms_indices(xy, conf, cls)
        return Detections(xy[keep], conf[keep], cls[keep])

    def _phone_scan(self, rt, img, tracks: list) -> list:
        """Zoomed phone detection. A phone is a few pixels in a wide office view, so each person's box is cropped
        from the full-resolution frame and run through the detector on its own. A phone found there counts only
        if it is *touched*: the pose model puts a wrist at it (or it is at the face with a hand close by); without
        the pose model, only a phone that moved since the last scan counts (one lying on the desk doesn't).
        Every person about every PHONE_SCAN_EVERY s (PHONE_RESCAN_EVERY while a phone is near them), at most
        PHONE_SCANS_PER_SEC per camera. Returns phone detections in frame coordinates: label "cell phone"
        (touched, linked to the holder) or "phone on desk" (drawn faintly, never counted)."""
        now = time.monotonic()
        rt.scan_budget = [x for x in rt.scan_budget if now - x < 1.0]
        h, w = img.shape[:2]
        # people a phone was just seen near come first (re-checked every PHONE_RESCAN_EVERY s, so a use is
        # confirmed within a fraction of a second); everyone else in turn, longest unchecked first
        people = sorted((t for t in tracks if t.label == "person" and t.conf >= 0.3),
                        key=lambda t: (now - rt.phone_near.get(t.id, -1e9) >= 3, rt.scan_at.get(t.id, 0.0)))
        phone_id = self.detector.class_ids(["cell phone"])
        lookalike = self.detector.class_ids(list(PHONE_LOOKALIKES))
        phone_cls = phone_id + lookalike
        found = []
        for t in people:
            if len(rt.scan_budget) >= PHONE_SCANS_PER_SEC:
                break
            every = PHONE_RESCAN_EVERY if now - rt.phone_near.get(t.id, -1e9) < 3 else PHONE_SCAN_EVERY
            if now - rt.scan_at.get(t.id, 0.0) < every:
                continue
            bw, bh = t.box[2] - t.box[0], t.box[3] - t.box[1]
            x1, y1 = max(0, int((t.box[0] - 0.15 * bw) * w)), max(0, int((t.box[1] - 0.05 * bh) * h))
            x2, y2 = min(w, int((t.box[2] + 0.15 * bw) * w)), min(h, int((t.box[3] + 0.05 * bh) * h))
            if x2 - x1 < 24 or y2 - y1 < 24:
                continue
            rt.scan_at[t.id] = now
            rt.scan_budget.append(now)
            rt.phone_stats["scans"] += 1
            crop = img[y1:y2, x1:x2]
            p_use = None
            if self.phone_cls is not None:
                try:
                    p_use = self.phone_cls.prob(crop)
                except Exception as e:
                    log.warning("phone-use classifier failed", extra={"camera": rt.id, "error": str(e)})
            dets = _drop_lookalikes(self.detector.detect(crop, conf=0.25, classes=phone_cls), phone_id)
            if len(dets) == 0:
                if p_use is not None and p_use >= CLS_ALONE:   # phone hidden in the hand / at the ear
                    rt.phone_near[t.id] = now
                    pb = (t.box[0] + 0.35 * bw, t.box[1] + 0.25 * bh, t.box[2] - 0.35 * bw, t.box[1] + 0.45 * bh)
                    rt.phone_stats["hits"] += 1
                    rt.phone_stats["touched"] += 1
                    rt.phone_recent.appendleft({"at": time.strftime("%H:%M:%S"), "person": t.id, "conf": round(p_use, 2),
                                                "inHand": True, "how": "classifier (phone not visible)",
                                                "pUse": round(p_use, 2)})
                    found.append(Track(0, "cell phone", p_use, pb, p_use, 1, holder=t.id))
                continue
            rt.phone_near[t.id] = now
            kp = None
            if self.pose is not None:
                try:
                    kp = self.pose.main_person(crop)
                    rt.phone_stats["poseChecks"] += 1
                except Exception as e:
                    log.warning("pose check failed", extra={"camera": rt.id, "error": str(e)})
            for b, c in zip(dets.xyxy, dets.conf):
                box = ((x1 + float(b[0])) / w, (y1 + float(b[1])) / h, (x1 + float(b[2])) / w, (y1 + float(b[3])) / h)
                if kp is not None:
                    touched, how = phone_touched(kp, b, y2 - y1)
                    moved = _phone_moved(rt, t.id, box)
                    if how == "near hand" and not moved:
                        touched, how = False, "near hand, not moving"
                elif self.pose is None:   # no pose model: a phone that moved since the last scan is in use
                    prev = rt.phone_pos.get(t.id)
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    size = max(box[2] - box[0], box[3] - box[1])
                    touched = prev is not None and ((cx - prev[0]) ** 2 + (cy - prev[1]) ** 2) ** 0.5 > 0.25 * size
                    how = "moved" if touched else "still"
                    rt.phone_pos[t.id] = (cx, cy)
                else:
                    touched, how = False, "no hands seen"
                if p_use is not None:   # the classifier sees the whole person: it confirms or vetoes
                    if not touched and p_use >= CLS_WITH_PHONE:
                        touched, how = True, "classifier"
                    elif touched and p_use < CLS_VETO and c < 0.6:
                        touched, how = False, "classifier: not using a phone"
                if self._resting_phone(rt, box, touched, now) and touched:
                    touched, how = False, "lying on the desk (not picked up)"
                _phone_debug(rt.id, t.id, crop, b, kp, touched, how, float(c), p_use)
                rt.phone_stats["hits"] += 1
                rt.phone_stats["touched"] += int(touched)
                rt.phone_recent.appendleft({"at": time.strftime("%H:%M:%S"), "person": t.id,
                                            "conf": round(float(c), 2), "inHand": touched, "how": how,
                                            "pUse": round(p_use, 2) if p_use is not None else None})
                found.append(Track(0, "cell phone" if touched else "phone on desk", float(c), box, float(c), 1,
                                   holder=t.id if touched else None))
        rt.scan_at = {k: v for k, v in rt.scan_at.items() if now - v < 30}
        rt.phone_near = {k: v for k, v in rt.phone_near.items() if now - v < 30}
        return found

    def _chair_ok(self, rt, tr, img) -> bool:
        """The detector's 'chair' also fires on coloured desk divider panels, monitor backs and shelf edges. A real
        chair is at most CHAIR_MAX_ASPECT times wider than tall, has CHAIR_MIN_CONF, and is not mostly one strong
        colour (CHAIR_MAX_COLOURED; office chairs are black / grey mesh, dividers are orange or green panels).
        Decided once per track and re-checked every 60 frames."""
        hit = rt.chair_ok.get(tr.id)
        if hit is not None and rt.frame_idx - hit[1] < 60:
            return hit[0]
        ok = _chair_box_ok(img, tr.box, tr.mean_conf)
        rt.chair_ok[tr.id] = (ok, rt.frame_idx)
        if len(rt.chair_ok) > 500:
            rt.chair_ok = {k: v for k, v in rt.chair_ok.items() if rt.frame_idx - v[1] < 300}
        return ok

    def _resting_phone(self, rt, box, touched: bool, now: float) -> bool:
        """Remember phones that stay in one place. A phone is resting on the desk (touching it doesn't count
        until it is picked up, i.e. moves away from its spot) when it
        * has lain in its spot for RESTING_SEC and was seen at least once without a hand on it, or
        * hasn't moved at all (centre within STILL_FRAC of its size) for STILL_SEC, even with a hand beside it
          (typing next to a phone lying on the desk). A phone held in use jiggles in the hand, so it never does."""
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        size = max(box[2] - box[0], box[3] - box[1], 1e-3)
        spot = None
        for r in rt.resting:
            if ((cx - r["x"]) ** 2 + (cy - r["y"]) ** 2) ** 0.5 <= 0.6 * max(size, r["size"]):
                spot = r
                break
        if spot is None:
            rt.resting.append({"x": cx, "y": cy, "size": size, "first": now, "last": now, "free": not touched,
                               "sx": cx, "sy": cy, "still": now})
            return False
        moved = ((cx - spot["x"]) ** 2 + (cy - spot["y"]) ** 2) ** 0.5 > 0.3 * spot["size"]
        if moved:   # picked up: forget the spot
            rt.resting.remove(spot)
            return False
        if ((cx - spot.get("sx", cx)) ** 2 + (cy - spot.get("sy", cy)) ** 2) ** 0.5 > STILL_FRAC * spot["size"]:
            spot["sx"], spot["sy"], spot["still"] = cx, cy, now   # it moved a little: handled
        spot["last"] = now
        spot["free"] = spot["free"] or not touched
        rt.resting = [r for r in rt.resting if now - r["last"] < 60]
        return (spot["free"] and now - spot["first"] >= RESTING_SEC) or now - spot.get("still", now) >= STILL_SEC

    def _gap_for_background(self, rt, now: float) -> bool:
        """Run a background detection only if no watched camera's next frame arrives before it finishes, so
        live frames are processed on time (no bursts). A background camera that is already a full period late
        runs anyway: its alert analysis rate must not drop."""
        if not self.watched or now - rt.next_due > 1.0 / max(rt.eff_fps, 1.0):
            return True
        need = self.infer_ms / 1000.0
        for cid in list(self.watched):
            w = self.cams.get(cid)
            s = w.stream if w else None
            if s is None or s.status != "online" or s.decode_fps <= 0:
                continue
            if s.seq == w.last_seq and s.frame_at + 1.0 / s.decode_fps - now < need:
                return False
        return True

    def _live_frame(self, rt, img, wall, tracks, infer_ms, seq):
        from .live import LiveFrame
        ov = {"zones": [], "lines": [], "track_text": {}, "notes": [], "hud": [],
              "names": rt.faces.labels() if rt.faces is not None else {}}
        for hd in rt.handlers:
            if not hd.frame_based:
                continue
            o = hd.live_overlay()
            for k in ("zones", "lines", "notes", "hud"):
                ov[k] += [x for x in o.get(k) or [] if x is not None]
            ov["track_text"].update(o.get("track_text") or {})
        if rt.chair_states:   # chairs: occupied -> only the person; left -> red timer; never used -> "empty chair"
            tracks = [t for t in tracks if t.label != "chair"]
            away = next((h for h in rt.handlers if h.code == "away_from_desk"), None)
            limit = float(away.threshold or 1800) if away is not None else None
            now = time.monotonic()
            for s in rt.chair_states:
                if s["occupied"]:
                    continue
                tid = CHAIR_MAP_ID + s["id"]
                tracks.append(Track(tid, "chair", 1.0, s["box"], 1.0, 1))
                if s["left_at"] is not None:
                    gone = now - s["left_at"]
                    if limit is None:
                        text = f"left {_clock(gone)}"
                    elif s["alerted"] == s["left_at"]:
                        text = f"left {_clock(gone)} · alerted"
                    else:
                        text = f"left {_clock(gone)} · alert {_clock(max(0.0, limit - gone))}"
                    ov["track_text"][tid] = (text, "red")
                else:
                    ov["track_text"][tid] = ("empty", "blue")
        ov["zones"] = [z for i, z in enumerate(ov["zones"]) if z not in ov["zones"][:i]]   # same zone, drawn once
        ov["lines"] = [z for i, z in enumerate(ov["lines"]) if z not in ov["lines"][:i]]
        alert = rt.alert[0] if rt.alert and time.monotonic() < rt.alert[1] else None
        return LiveFrame(img, int(wall * 1000), tracks, ov, infer_ms, rt.stream.decode_ms, alert, seq)

    def _predict(self, rt, img, fraction: float) -> list:
        """Kalman-predicted boxes of the live tracks for a frame between two detections (ByteTrack state
        xyah + velocity per update; `fraction` of the way to the next update)."""
        h, w = img.shape[:2]
        out = []
        for st in list(rt.tracker.tracked_stracks):
            m = getattr(st, "mean", None)
            if m is None or not st.is_activated:
                continue
            x, y, a, hh = (m[:4] + fraction * m[4:8]).tolist()
            ww = a * hh
            info = rt.tracks.get(st.track_id, {"sum": st.score, "n": 1})
            label = self.detector.names.get(int(st.cls), str(st.cls))
            if rt.phone_scan and label == "cell phone":
                label = "phone on desk"   # same as on detected frames: only the per-person scan says "in use"
            out.append(Track(st.track_id, label, float(st.score),
                             ((x - ww / 2) / w, (y - hh / 2) / h, (x + ww / 2) / w, (y + hh / 2) / h),
                             info["sum"] / max(info["n"], 1), info["n"]))
        return out

    def _process(self, rt: CameraRuntime, img: np.ndarray, wall: float) -> tuple[list, float | None]:
        """Detector + tracker + handlers on one frame. Returns this frame's tracks and the inference ms."""
        rt.count_fps()
        if not rt.needs_detector():
            return [], None
        h, w = img.shape[:2]
        classes = self.detector.class_ids(sorted(rt.labels)) if rt.labels else None
        t0 = time.monotonic()
        try:
            dets = self._detect_tiled(img, classes)
            self.detector_errors = 0
        except Exception as e:
            self.detector_errors += 1
            self.detector_error = str(e)
            raise
        ms = (time.monotonic() - t0) * 1000
        rt.infer_ms = ms
        self.infer_ms = ms if self.infer_count == 0 else self.infer_ms * 0.95 + ms * 0.05
        self.infer_count += 1
        self._infer_n += 1
        if time.monotonic() - self._infer_t >= 2.0:
            self.infer_fps = round(self._infer_n / (time.monotonic() - self._infer_t), 1)
            self._infer_t, self._infer_n = time.monotonic(), 0
        rt.frame_idx += 1
        tracks = []
        lock = getattr(rt, "state_lock", None) or contextlib.nullcontext()
        with lock:
            for o in run_tracker(rt.tracker, dets):
                st = rt.tracks.setdefault(o.track_id, {"sum": 0.0, "n": 0, "last": 0})
                st["sum"] += o.score
                st["n"] += 1
                st["last"] = rt.frame_idx
                b = o.xyxy
                tracks.append(Track(o.track_id, self.detector.names.get(o.cls, str(o.cls)), o.score,
                                    (float(b[0]) / w, float(b[1]) / h, float(b[2]) / w, float(b[3]) / h),
                                    st["sum"] / st["n"], st["n"]))
            last = getattr(rt, "det_wall", None)
            if last is not None and 0 < wall - last < 2.0:
                rt.det_dt = rt.det_dt * 0.8 + (wall - last) * 0.2
            rt.det_wall = wall
        if rt.phone_scan:
            for tr in tracks:     # whole-frame phones are only hints; the per-person scan decides
                if tr.label == "cell phone":
                    tr.label = "phone on desk"
            tracks += self._phone_scan(rt, img, tracks)
        if getattr(rt, "fire_scan", False) and getattr(self, "fire_model", None) is not None:
            tracks += self._fire_scan(rt, img)
        gone = [tid for tid, st in rt.tracks.items() if rt.frame_idx - st["last"] > FORGET_AFTER]
        for tid in gone:
            del rt.tracks[tid]
            for hd in rt.frame_handlers:
                hd.forget(tid)
        if any(tr.label == "chair" for tr in tracks):   # desk dividers / monitor backs are not chairs
            tracks = [tr for tr in tracks if tr.label != "chair" or self._chair_ok(rt, tr, img)]
        rt.last_tracks = tracks
        if rt.faces is not None:
            rt.face_input = (img, tracks, wall)
        ctx = FrameCtx(rt.id, time.monotonic(), wall, w, h, tracks, (self.eff or {}).get("timezone"), faces=rt.faces)
        with lock:
            for hd in rt.frame_handlers:
                if not getattr(hd, "all_hours", False) and not hd.active(wall):
                    continue
                try:
                    for res in hd.frame(ctx):
                        self.emit(rt.id, hd, res, img)
                    rt.errors.pop(hd.key, None)
                except Exception as e:
                    if rt.errors.get(hd.key) != str(e):
                        log.exception("handler failed", extra={"camera": rt.id, "event": hd.key})
                    rt.errors[hd.key] = str(e)
            if getattr(rt, "chair_map", None) or getattr(rt, "chair_states", None):
                try:      # chair states on every detection (not only on the 1 s tick): "left" shows at once
                    self._update_chairs(rt, time.monotonic(), wall)
                except Exception:
                    log.exception("chair states failed", extra={"camera": rt.id})
        return tracks, ms

    # --- live view ------------------------------------------------------------------------------------
    def set_watched(self, ids: set[str], stream_cfg: dict):
        """Cameras the portal is watching now (from the /edge/live long poll)."""
        with self.lock:
            self.cloud_watched = set(ids)
            self.stream_cfg = dict(stream_cfg or {})
            self._sync_watch()

    def touch_local(self, camera_id: str) -> bool:
        """The local dashboard is showing this camera's live view (kept alive by every frame it pulls)."""
        if camera_id not in self.cams:
            return False
        new = camera_id not in self.local_viewers
        self.local_viewers[camera_id] = time.monotonic()
        sink = self.watched.get(camera_id)
        if new or sink is None or sink.stop_event.is_set():
            with self.lock:
                self._sync_watch()
        return True

    def live_jpeg(self, camera_id: str):
        sink = self.watched.get(camera_id)
        return (sink.jpeg_seq, sink.jpeg) if sink is not None else (0, None)

    def _sync_watch(self):
        """Sinks for portal-watched ∪ locally watched cameras; only portal-watched ones upload."""
        from .live import LiveSink
        now = time.monotonic()
        self.local_viewers = {c: t for c, t in self.local_viewers.items() if now - t < 5 and c in self.cams}
        ids = set(self.cloud_watched) | set(self.local_viewers)
        cfg = self.stream_cfg or {}
        for cid in list(self.watched):
            if cid not in ids or cid not in self.cams:
                self._unwatch(cid)
        for cid in ids:
            rt = self.cams.get(cid)
            if rt is None:
                continue
            sink = self.watched.get(cid)
            if sink is not None and sink.stop_event.is_set():   # ended (e.g. by the cloud) but listed again
                self._unwatch(cid)
                sink = None
            tz = (self.eff or {}).get("timezone")
            upload = cid in self.cloud_watched
            if sink is None:
                sink = self.watched[cid] = LiveSink(rt.cfg, self.edge, self.licence, cfg, tz, upload=upload).start()
                threading.Thread(target=self._live_pump, args=(rt, sink), daemon=True, name=f"live-{cid}").start()
                log.info("live view started", extra={"camera": cid, "fps": cfg.get("fps"), "portal": upload})
            else:
                sink.update(cfg, tz, upload=upload)
        self.live_fps = float(cfg.get("fps") or 30)

    def _unwatch(self, cid: str):
        sink = self.watched.pop(cid, None)
        if sink is not None:
            threading.Thread(target=sink.stop, daemon=True).start()
            log.info("live view stopped", extra={"camera": cid})

    def office_state(self) -> list[dict]:
        """Live state of the stateful handlers (desks, away countdowns, phone use) per camera."""
        now = time.monotonic()
        out = []
        for rt in list(self.cams.values()):
            chairs = self.chairs_now(rt)
            for hd in rt.handlers:
                if hasattr(hd, "state"):
                    try:
                        items = hd.state(now)
                        if chairs is not None:
                            for it in items:
                                if "emptyChairs" in it:
                                    it.update(emptyChairs=sum(1 for _, o in chairs if not o), chairs=len(chairs),
                                              chairSource="claude")
                        out.append({"cameraId": rt.id, "cameraName": rt.cfg.get("name"), "eventCode": hd.code,
                                    "eventName": hd.name, "items": items})
                    except Exception:
                        log.exception("state view failed", extra={"camera": rt.id, "event": hd.code})
                elif hd.code == "head_count":
                    out.append({"cameraId": rt.id, "cameraName": rt.cfg.get("name"), "eventCode": hd.code,
                                "eventName": hd.name, "items": [{"people": hd.hc.level() or 0}]})
                elif hd.code == "office_grouping":
                    out.append({"cameraId": rt.id, "cameraName": rt.cfg.get("name"), "eventCode": hd.code,
                                "eventName": hd.name,
                                "items": [{"size": len(g["ids"]), "sec": int(now - g["start"]), "alerted": g["alerted"]}
                                          for g in hd.groups]})
        return out

    def watched_ids(self) -> set[str]:
        return {cid for cid, s in self.watched.items() if not s.stop_event.is_set()}

    def live_health(self) -> dict:
        out = {}
        for cid, s in list(self.watched.items()):
            rt = self.cams.get(cid)
            dec = rt.stream.decode_fps if rt and rt.stream else 0
            out[cid] = {**s.last_report, "detectEvery": round(dec * rt.det_dt, 1) if rt and dec else None,
                        "detectionsPerSec": round(1 / rt.det_dt, 1) if rt and rt.det_dt else None,
                        "decodeFps": rt.stream.decode_fps if rt and rt.stream else None}
        return out

    # --- 1 s tick ---------------------------------------------------------------------------------------
    def _tick_loop(self):
        last_device = 0.0
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._supervise()
                self._tick(t0)
                if self.device_monitor is not None and t0 - last_device >= 30 and self.running:
                    last_device = t0
                    for code, settings, res in self.device_monitor.check(self):
                        self.emit(None, _DeviceEvent(code, settings), res, None)
            except Exception:
                log.exception("engine tick failed")
            self.stop_event.wait(max(0.0, 1.0 - (time.monotonic() - t0)))

    def _supervise(self):
        valid = self.licence.is_valid()
        if not valid and (self.running or self.cams):
            self.suspend(self.licence.view().get("lastError") or f"Licence is {self.licence.state()}")
        elif valid and not self.running and self.raw:
            self.apply(self.raw)

    def _tick(self, now: float):
        wall = time.time()
        with self.lock:
            cams = list(self.cams.values())
        for rt in cams:
            if rt.chair_map and now - (rt.survey or {}).get("at", 0) >= SURVEY_SEC and self.detector is not None:
                try:
                    self._survey(rt)
                except Exception:
                    log.exception("zoomed survey failed", extra={"camera": rt.id})
        for rt in cams:
            try:
                with getattr(rt, "state_lock", None) or contextlib.nullcontext():
                    self._update_chairs(rt, now, wall)
            except Exception:
                log.exception("chair states failed", extra={"camera": rt.id})
        with self.lock:
            if any(now - t >= 5 for t in self.local_viewers.values()):
                self._sync_watch()   # the local dashboard stopped watching
        self._budget(cams)
        for rt in cams:
            s = rt.stream
            if s is not None:
                rt.state.status, rt.state.message = s.status, s.message
                rt.state.offline_since, rt.state.ever_online = s.offline_since, s.ever_online
                if rt.needs_stats() and s.status == "online":
                    _, img, _, _ = s.latest()
                    if img is not None:
                        rt.state.stats, rt.ref = image_stats(img, rt.ref)
                        rt.state.stats_at = now
            for hd in rt.handlers:
                if not hd.active(wall):
                    continue
                try:
                    with getattr(rt, "state_lock", None) or contextlib.nullcontext():
                        results = hd.tick(now, wall, rt.state)
                    for res in results:
                        self.emit(rt.id, hd, res, None)
                except Exception as e:
                    if rt.errors.get(hd.key) != str(e):
                        log.exception("handler tick failed", extra={"camera": rt.id, "event": hd.key})
                    rt.errors[hd.key] = str(e)

    def _budget(self, cams: list[CameraRuntime]):
        """Share the detector. Unwatched cameras keep their analysis rate (lowered in proportion only when even
        they don't fit). Watched cameras then get the detector on every frame while it fits and inference
        stays under 30 ms; the extra ones every 2nd (or 3rd) frame, with tracker-predicted boxes between."""
        users = [rt for rt in cams if rt.needs_detector() and rt.stream and rt.stream.status == "online"]
        background = [rt for rt in users if rt.id not in self.watched]
        live = sorted((rt for rt in users if rt.id in self.watched), key=lambda r: r.id)
        if self.infer_ms <= 0:
            for rt in cams:
                rt.eff_fps, rt.live_stride = rt.target_fps, 1
            return
        capacity = 0.85 * 1000.0 / self.infer_ms
        demand = sum(rt.target_fps for rt in background)
        scale = min(1.0, capacity / demand) if demand else 1.0
        for rt in cams:
            rt.eff_fps = max(1.0, rt.target_fps * scale) if rt in background else rt.target_fps
        avail = capacity - demand * scale
        wants = {rt.id: min(self.live_fps, rt.stream.decode_fps or self.live_fps) for rt in live}
        # smallest common stride that fits (fair: no camera starves the others), then every-frame detection
        # for the first cameras while spare capacity remains and inference is fast enough
        stride = 1 if self.infer_ms <= 30 else 2
        while stride < 4 and sum(wants.values()) / stride > avail:
            stride += 1
        spare = avail - sum(wants.values()) / stride
        for rt in live:
            rt.live_stride = stride
            extra = wants[rt.id] * (1 - 1 / stride)
            if stride > 1 and self.infer_ms <= 30 and extra <= spare:
                rt.live_stride = 1
                spare -= extra

    # --- results -> incidents -----------------------------------------------------------------------
    def emit(self, camera_id: str | None, handler, res: Result, frame: np.ndarray | None):
        """Office alerts go to Claude for a second opinion first (when configured); everything else is spooled."""
        area_details(handler, res.details)
        self._attach_identity(camera_id, res)
        if (self.claude is not None and getattr(self.s, "claude_verify", True) and res.code in VERIFY_CODES
                and handler.kind == "alert" and frame is not None and camera_id
                and not res.details.get("verifiedBy")):
            try:
                self.claude_queue.put_nowait((camera_id, handler, res, frame.copy()))
                return
            except queue.Full:
                res.details["verifiedBy"] = "local (Claude busy)"
        self._emit_now(camera_id, handler, res, frame)

    def _attach_identity(self, camera_id, res: Result):
        """The AI ID of the person the event is about (locked identities only; never a guess, never a name)."""
        rt = self.cams.get(camera_id) if camera_id else None
        ft = getattr(rt, "faces", None)
        d = res.details
        if ft is None or d.get("employeeId"):
            return
        if res.code == "office_grouping":
            whos = [ft.who(t) for t in d.get("trackIds") or []]
            ids = sorted({i["employeeId"] for i in whos if i and i.get("employeeId")})
            pids = sorted({i["personId"] for i in whos if i and not i.get("employeeId") and i.get("personId")})
            if ids:
                d["employeeIds"] = ids
            if pids:
                d["personIds"] = pids
            return
        ident = ft.who(d.get("trackId", d.get("lastTrackId")))
        if ident and not ident.get("employeeId"):
            d["personId"] = ident["personId"]          # not an employee: their auto person ID
            return
        if ident:
            d.update({k: v for k, v in ident.items() if v is not None and not (k == "trackId" and "trackId" not in d
                                                                               and "lastTrackId" in d)})

    def _emit_now(self, camera_id: str | None, handler, res: Result, frame: np.ndarray | None):
        upload = (self.eff or {}).get("upload") or {}
        when = res.wall or time.time()
        incident = {
            "id": str(uuid.uuid4()),
            "cameraId": camera_id,
            "eventCode": res.code,
            "occurredAt": iso_ms(when),
            "confidence": round(min(1.0, max(0.0, float(res.confidence))), 4),
            "value": int(res.value) if res.value is not None else None,
            "details": trim_details(res.details),
        }
        snap = None
        if res.snapshot and frame is not None and handler.kind == "alert":
            snap = encode_jpeg(draw_boxes(frame, res.boxes, getattr(res, "zones", ())), 1280, int(upload.get("snapshotMaxKb") or 800))
        try:
            self.spool.add(incident, snap, getattr(handler, "severity", "low"))
        except Exception:
            log.exception("could not spool a result")
            return
        rt = self.cams.get(camera_id) if camera_id else None
        self.result_seq += 1
        if snap is not None:
            self.snapshots[self.result_seq] = snap
            for old_seq in sorted(self.snapshots)[:-SNAPSHOTS_KEPT]:
                del self.snapshots[old_seq]
        self.results.append({**{k: incident[k] for k in ("id", "cameraId", "eventCode", "occurredAt", "confidence",
                                                         "value", "details")},
                             "seq": self.result_seq, "eventName": getattr(handler, "name", res.code),
                             "kind": handler.kind, "severity": getattr(handler, "severity", "low"),
                             "cameraName": rt.cfg.get("name") if rt else None, "hasSnapshot": snap is not None})
        if rt is not None and handler.kind == "alert":
            rt.alert = (getattr(handler, "name", res.code), time.monotonic() + ALERT_SHOW_SEC)
        self.recent.appendleft({"at": incident["occurredAt"], "cameraId": camera_id, "eventCode": res.code,
                                "value": incident["value"], "confidence": incident["confidence"],
                                "snapshot": snap is not None})
        log.info("result", extra={"camera": camera_id, "event": res.code, "value": incident["value"],
                                  "confidence": incident["confidence"]})

    # --- Claude second opinion ----------------------------------------------------------------------
    def _claude_verify_loop(self):
        """Alerts wait here for Claude's verdict: confirmed -> sent; rejected -> dropped (and the handler told);
        Claude unreachable -> the local decision stands."""
        while not self.stop_event.is_set():
            try:
                job = self.claude_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            self._claude_verify_one(*job)

    def _claude_verify_one(self, camera_id, handler, res: Result, frame):
        box = res.boxes[0][0] if res.boxes else (0.0, 0.0, 1.0, 1.0)
        try:
            v = self.claude.verify(res.code, frame, box)
        except Exception as e:
            log.warning("Claude check failed; local decision stands", extra={"event": res.code, "error": str(e)[:200]})
            res.details["verifiedBy"] = "local (Claude unavailable)"
            self._emit_now(camera_id, handler, res, frame)
            return
        entry = {"at": iso_ms(time.time()), "cameraId": camera_id, "eventCode": res.code,
                 "confirmed": bool(v["confirmed"]), "confidence": round(float(v["confidence"]), 2),
                 "reason": str(v["reason"])[:200]}
        self.claude_verdicts.appendleft(entry)
        if v["confirmed"]:
            self.claude_counts["confirmed"] += 1
            res.details.update(verifiedBy="claude", claudeConfidence=entry["confidence"], claudeReason=entry["reason"])
            self._emit_now(camera_id, handler, res, frame)
        else:
            self.claude_counts["rejected"] += 1
            log.info("Claude rejected an alert", extra=entry)
            if hasattr(handler, "on_rejected"):
                try:
                    handler.on_rejected(res)
                except Exception:
                    log.exception("on_rejected failed")

    def _claude_audit_loop(self):
        """Every CLAUDE_AUDIT_SECONDS: Claude checks each office camera's frame. Its people count becomes the
        head-count reading, and phone users the local AI missed become alerts (already verified)."""
        while not self.stop_event.is_set():
            every = float(getattr(self.s, "claude_audit_seconds", 60) or 0)
            if every <= 0:
                self.stop_event.wait(30)
                continue
            if self.running:
                for rt in list(self.cams.values()):
                    if not any(h.code in AUDIT_CODES for h in rt.handlers):
                        continue
                    s = rt.stream
                    if s is None or s.status != "online":
                        continue
                    frame = s.latest()[1]
                    if frame is None:
                        continue
                    t0 = time.monotonic()
                    try:
                        a = self.claude.audit(frame)
                    except Exception as e:
                        log.warning("Claude scene check failed", extra={"camera": rt.id, "error": str(e)[:200]})
                        continue
                    self.claude_audits[rt.id] = {"at": iso_ms(time.time()), "latencyMs": int((time.monotonic() - t0) * 1000),
                                                 **{k: a[k] for k in ("people_in_frame", "seated", "standing_or_walking",
                                                                      "empty_chairs", "notes")},
                                                 "phoneUsers": len(a["phone_users"]), "groups": len(a["groups"])}
                    self._apply_audit(rt, a, every)
                    if getattr(self.s, "collect_phone_training", True):
                        try:
                            self._collect_training(rt, frame, a)
                        except Exception:
                            log.exception("training crop collection failed")
            self.stop_event.wait(every)

    def _apply_audit(self, rt, a: dict, every: float):
        until = time.monotonic() + every * 1.5
        rt.chair_map = [{"box": tuple(min(1.0, max(0.0, v / 1000.0)) for v in c["box"]), "occupied": bool(c["occupied"])}
                        for c in a.get("chairs") or [] if len(c.get("box") or []) == 4
                        and c["box"][2] > c["box"][0] and c["box"][3] > c["box"][1]]
        rt.chair_map_until = until
        for hd in rt.handlers:
            if hasattr(hd, "set_external"):
                hd.set_external(a["people_in_frame"], until)
        phone = next((h for h in rt.handlers if hasattr(h, "external_use")), None)
        if phone is None:
            return
        people = [t for t in rt.last_tracks if t.label == "person"]
        for u in a["phone_users"]:
            if float(u["confidence"]) < 0.7 or len(u["box"]) != 4:
                continue
            b = tuple(min(1.0, max(0.0, v / 1000.0)) for v in u["box"])
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            match = min((t for t in people if t.box[0] <= cx <= t.box[2] and t.box[1] <= cy <= t.box[3]),
                        key=lambda t: (t.box[2] - t.box[0]) * (t.box[3] - t.box[1]), default=None)
            if match is not None:
                phone.external_use(match.id, match.box, float(u["confidence"]), str(u["how"])[:80])

    def _survey(self, rt):
        """Zoomed look at the full-resolution frame (2 x 3 overlapping tiles): finds the small, far chairs and the
        half-hidden people the normal 640 px pass misses. Runs every SURVEY_SEC while Claude's chair map is used."""
        s = rt.stream
        img = s.latest()[1] if s is not None else None
        if img is None:
            return
        h, w = img.shape[:2]
        tw, th = min(w, int(w * 0.42)), min(h, int(h * 0.56))
        cls = self.detector.class_ids(["person", "chair"])
        pid = self.detector.class_ids(["person"])[0]
        people, chairs = [], []
        for y0 in (0, h - th):
            for x0 in (0, (w - tw) // 2, w - tw):
                d = self.detector.detect(img[y0:y0 + th, x0:x0 + tw], conf=0.3, classes=cls)
                for b, c, k in zip(d.xyxy, d.conf, d.cls):
                    box = ((x0 + float(b[0])) / w, (y0 + float(b[1])) / h, (x0 + float(b[2])) / w, (y0 + float(b[3])) / h)
                    (people if int(k) == pid else chairs).append((box, float(c)))
        chairs = [(b, c) for b, c in _nms(chairs) if _chair_box_ok(img, b, c)]
        rt.survey = {"people": _nms(people), "chairs": chairs, "at": time.monotonic()}

    def chairs_now(self, rt) -> list[tuple[tuple, bool]] | None:
        """[(chair box, occupied)] from Claude's chair map (None without a recent one). Between checks a person the
        local AI sees on a chair marks it occupied at once; a chair Claude saw occupied stays occupied until the
        next check (Claude also sees people hidden behind monitors)."""
        if not rt.chair_map or time.monotonic() > rt.chair_map_until:
            return None
        people = [t.box for t in rt.last_tracks if t.label == "person" and t.conf >= 0.3]
        survey = rt.survey if rt.survey and time.monotonic() - rt.survey["at"] < 3 * SURVEY_SEC else None
        if survey:
            people += [b for b, _ in survey["people"]]
        out = []
        for c in rt.chair_map:
            b = c["box"]
            if survey:   # Claude's boxes are approximate: snap to the chair the local detector sees there
                best = max(survey["chairs"], key=lambda sc: _iou(b, sc[0]), default=None)
                if best is not None and _iou(b, best[0]) >= 0.25:
                    b = best[0]
            if any(_iou(b, o[0]) > 0.5 for o in out):
                continue   # the same chair twice
            out.append((b, c["occupied"] or _covered(b, people)))
        if survey:   # chairs Claude didn't list but the zoomed survey sees (they passed the divider check)
            for b, _ in survey["chairs"]:
                if not any(_iou(b, o[0]) > 0.3 for o in out):
                    out.append((b, _covered(b, people)))
        return out

    def _update_chairs(self, rt, now: float, wall: float):
        """Each chair keeps a state across frames: occupied, left (someone sat there and got up: the time since
        they left runs, and the away alert fires at the event's threshold), or empty (nobody sat there).
        Sitting down counts after SIT_CONFIRM_SEC, leaving after LEAVE_CONFIRM_SEC (no flicker from a missed
        frame or a stretch)."""
        current = self.chairs_now(rt)
        away = next((h for h in rt.handlers if h.code == "away_from_desk"), None)
        if current is None:
            rt.chair_states = []
            if away is not None:
                away.chair_items = None
            return
        states = rt.chair_states
        ft = getattr(rt, "faces", None)
        people = [t for t in rt.last_tracks if t.label == "person"] if ft is not None else []
        for box, covered in current:
            st = max(states, key=lambda s: _iou(box, s["box"]), default=None)
            if st is None or _iou(box, st["box"]) < 0.3:
                rt.chair_seq += 1
                st = {"id": rt.chair_seq, "box": box, "occupied": covered, "ever": covered,
                      "since": now, "left_at": None, "left_wall": None, "cover": now if covered else None,
                      "uncover": None if covered else now, "alerted": None}
                states.append(st)
            st["box"], st["seen"] = box, now
            if covered:
                st["cover"] = st["cover"] or now
                st["uncover"] = None
                sitter = max((p for p in people if _covered(box, [p.box])), key=lambda p: _iou(box, p.box),
                             default=None)
                ident = ft.who(sitter.id) if sitter is not None else None
                if ident:
                    st["identity"] = ident     # who sits here: the away alert is about them
                if not st["occupied"] and now - st["cover"] >= SIT_CONFIRM_SEC:
                    st.update(occupied=True, ever=True, since=st["cover"], left_at=None, left_wall=None, alerted=None)
                    if not ident:
                        st.pop("identity", None)   # someone new sat down: don't keep the previous person
            else:
                st["uncover"] = st["uncover"] or now
                st["cover"] = None
                if st["occupied"] and now - st["uncover"] >= LEAVE_CONFIRM_SEC:
                    st.update(occupied=False, left_at=st["uncover"], left_wall=wall - (now - st["uncover"]))
        rt.chair_states = [s for s in states if now - s.get("seen", now) < 600]
        if away is None:
            return
        limit = float(away.threshold or 1800)
        items = []
        for s in rt.chair_states:
            if not s["ever"]:
                continue
            gone = now - s["left_at"] if s["left_at"] is not None and not s["occupied"] else 0.0
            b = s["box"]
            items.append({"seat": f"chair-{s['id']}", "occupied": s["occupied"], "awaySec": int(gone),
                          "thresholdSec": int(limit), "remainingSec": int(max(0.0, limit - gone)),
                          "alerted": s["alerted"] is not None and s["alerted"] == s["left_at"],
                          "x": (b[0] + b[2]) / 2, "y": (b[1] + b[3]) / 2})
            if s["left_at"] is not None and not s["occupied"] and gone >= limit and s["alerted"] != s["left_at"] \
                    and away.active(wall):
                s["alerted"] = s["left_at"]
                frame = rt.stream.latest()[1] if rt.stream else None
                who = {k: v for k, v in (s.get("identity") or {}).items() if v is not None and k != "trackId"}
                if who.get("personId") and who.get("employeeId"):
                    who.pop("personId")
                if s.get("identity"):
                    who["lastTrackId"] = s["identity"]["trackId"]
                self.emit(rt.id, away, Result(away.code, int(gone), 1.0,
                                              {"desk": f"chair-{s['id']}", "awaySeconds": int(gone),
                                               "leftAt": iso_ms(s["left_wall"]), **who},
                                              snapshot=True, boxes=[(b, "empty chair")]), frame)
        away.chair_items = items

    def _collect_training(self, rt, frame, a: dict):
        """Office-specific training data for the phone-use model: every person in the frame Claude just checked,
        cropped like the phone scan crops, saved as phone/ (Claude saw them using a phone, confidence >= 0.8) or
        no_phone/ (Claude saw no phone use in the whole frame). Stays on the device (DATA_DIR/training)."""
        people = [t for t in rt.last_tracks if t.label == "person" and t.conf >= 0.4]
        if not people:
            return
        users = [tuple(v / 1000.0 for v in u["box"]) for u in a["phone_users"]
                 if float(u["confidence"]) >= 0.8 and len(u["box"]) == 4]
        base = Path(self.s.data_dir) / "training" / "phone_use" / "office"
        h, w = frame.shape[:2]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for t in people:
            cx, cy = (t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2
            if any(u[0] <= cx <= u[2] and u[1] <= cy <= u[3] for u in users):
                cls = "phone"
            elif not a["phone_users"]:
                cls = "no_phone"
            else:
                continue   # Claude saw a phone user it is not sure about: don't guess this person's label
            d = base / cls
            if cls == "no_phone" and d.exists() and sum(1 for _ in d.iterdir()) >= COLLECT_MAX_NEGATIVE:
                continue
            bw, bh = t.box[2] - t.box[0], t.box[3] - t.box[1]
            x1, y1 = max(0, int((t.box[0] - 0.15 * bw) * w)), max(0, int((t.box[1] - 0.05 * bh) * h))
            x2, y2 = min(w, int((t.box[2] + 0.15 * bw) * w)), min(h, int((t.box[3] + 0.05 * bh) * h))
            if x2 - x1 < 40 or y2 - y1 < 40:
                continue
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{rt.id[-8:]}_{stamp}_{t.id}.jpg"), frame[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 90])

    def claude_view(self) -> dict | None:
        if self.claude is None:
            return None
        return {"model": self.claude.model, "verify": getattr(self.s, "claude_verify", True),
                "auditSeconds": getattr(self.s, "claude_audit_seconds", 60), "stats": dict(self.claude.stats),
                **self.claude_counts, "queue": self.claude_queue.qsize(), "audits": dict(self.claude_audits),
                "verdicts": list(self.claude_verdicts)}

    # --- views -------------------------------------------------------------------------------------
    def latest_frame(self, camera_id: str) -> np.ndarray | None:
        rt = self.cams.get(camera_id)
        if rt is None or rt.stream is None:
            return None
        return rt.stream.latest()[1]

    def camera_status(self) -> list[dict]:
        out = []
        for rt in list(self.cams.values()):
            s = rt.stream
            out.append({"id": rt.id, "status": rt.state.status if s is None else s.status,
                        "fps": rt.fps if s and s.status == "online" else 0.0,
                        "message": (rt.state.message if s is None else s.message) or
                                   (next(iter(rt.errors.values())) if rt.errors else None)})
        return out

    def unsupported(self) -> list[dict]:
        out = [u for rt in list(self.cams.values()) for u in rt.unsupported]
        if self.detector is None:
            out += [{"camera": rt.id, "event": h.code, "reason": "detector model is not available"}
                    for rt in self.cams.values() for h in rt.frame_handlers]
        return out

    def health(self) -> dict:
        cams = []
        for rt in list(self.cams.values()):
            s = rt.stream
            cams.append({
                "id": rt.id, "name": rt.cfg.get("name"), "status": s.status if s else rt.state.status,
                "message": s.message if s else rt.state.message, "url": mask_url(rt.cfg.get("streamUrl") or ""),
                "analysedUrl": mask_url(s.active_url) if s else None,
                "backend": s.backend if s else None, "resolution": [s.width, s.height] if s else None,
                "decodeFps": s.decode_fps if s else 0.0, "fps": rt.fps, "targetFps": rt.target_fps,
                "effectiveFps": round(rt.eff_fps, 1), "droppedFrames": rt.dropped, "framesProcessed": rt.processed,
                "events": [h.code for h in rt.handlers], "unsupported": [u["event"] for u in rt.unsupported],
                "errors": rt.errors, "imageStats": rt.state.stats,
                "phoneScan": {**rt.phone_stats, "recent": list(rt.phone_recent),
                              "restingPhones": len(rt.resting)} if rt.phone_scan else None,
            })
        return {
            "running": self.running, "suspendedReason": self.suspended_reason,
            "configVersion": (self.eff or {}).get("version"), "timezone": (self.eff or {}).get("timezone"),
            "cameras": cams, "unsupportedEvents": self.unsupported(),
            "droppedByLicence": (self.eff or {}).get("dropped") or [],
            "models": {"detector": {"inferenceMs": round(self.infer_ms, 1), "inferencesPerSec": self.infer_fps,
                                    "perCallMs": {k: round(v, 1) for k, v in getattr(self.detector, "speed", {}).items()},
                                    "error": self.detector_error if self.detector_errors else None}},
            "recentResults": list(self.recent),
            "live": self.live_health(),
            "claude": self.claude_view(),
            "faces": self.faces_health(),
        }

    def faces_health(self) -> dict | None:
        """Employee recognition status; `list` (version / people / embeddings / rejected) is the heartbeat's
        health.faces."""
        if self.face_gallery is None:
            return None
        g = self.face_gallery
        return {"list": g.health(), "modelsLoaded": self.face_models is not None,
                "autoPersons": self.person_registry.health() if self.person_registry else None,
                "lastSyncError": g.last_error,
                "timing": dict(self.face_models.timing) if self.face_models else None,
                "worker": dict(self.face_worker.stats) if self.face_worker else None,
                "cameras": {rt.id: {**rt.faces.summary(), "recent": list(rt.__dict__.get("face_recent", []))[-8:]}
                            for rt in list(self.cams.values()) if rt.faces is not None}}


class _DeviceEvent:
    """Handler-like wrapper so device results go through `emit` like camera ones."""

    def __init__(self, code: str, settings: dict):
        self.code = code
        self.kind = "alert"
        self.severity = settings.get("severity") or "medium"
