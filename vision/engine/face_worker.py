"""Background thread: face checks (SCRFD + ArcFace) and body prints (OSNet) on the person tracks of every camera
that runs an office event. It works on the latest analysed frame of each camera, so the detector loop (and the
30 fps live view) never waits for it; a per-second budget keeps its GPU share small.

A face that matches no employee is compared with the auto-saved persons (person_registry); a person seen clearly
(identity.UNKNOWN_CHECKS good checks) who matches nobody at all is saved as a new person with their best face
pictures and a body picture, so the cloud can put a name on them."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque

import cv2
import numpy as np

from .face_models import align, sharpness, yaw_deg
from .identity import MARGIN, MATCH, MIN_FACE_PX, QUALITY_FACE_PX, QUALITY_YAW

log = logging.getLogger(__name__)

FACE_CHECKS_PER_SEC = 6       # (unused since the frame-wide face pass; kept for the budget helper)
FACE_ROUNDS_PER_SEC = 3       # per camera: one frame-wide face search checks everyone in view at once
MAX_FACES_PER_ROUND = 16      # faces turned into prints per round (2 ArcFace batches)
BODY_PER_ROUND = 4
ROUND_SEC = 0.05
LEARN_SCORE, LEARN_MARGIN, LEARN_PX, LEARN_YAW = 0.60, 0.15, 60, 35.0   # live print: clear repeat match
REST_PER_BUSY = 1.0           # after a round, rest as long as it took: faces get <= ~half the GPU, people detection the rest
MIN_SHARP = 25.0              # live frames: a face this blurry is not worth a check
SAMPLE_SHARP = 40.0           # a picture good enough to save for a new person
PERSON_MIN_CONF = 0.35
SAMPLES_KEPT = 5


def face_crop_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    """Top 45% of the person box, padded by 10% on every side (pixels, clipped)."""
    bw, bh = (box[2] - box[0]) * w, (box[3] - box[1]) * h
    x1, y1 = box[0] * w - 0.1 * bw, box[1] * h - 0.1 * bh
    x2, y2 = box[2] * w + 0.1 * bw, box[1] * h + 0.55 * bh
    return max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))


def frame_tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles for the frame-wide face search: 1 for small frames, 2 side by side for full HD,
    2 x 2 for 4K (each tile is shrunk to the detector's 640 px input)."""
    cols = 1 if w <= 1280 else 2
    rows = 1 if h <= 1300 else 2
    tw, th = int(w / cols * 1.1) if cols > 1 else w, int(h / rows * 1.1) if rows > 1 else h
    out = []
    for r in range(rows):
        for c in range(cols):
            x1 = 0 if cols == 1 else int(c * (w - tw) / (cols - 1))
            y1 = 0 if rows == 1 else int(r * (h - th) / (rows - 1))
            out.append((x1, y1, x1 + tw, y1 + th))
    return out


def assign_face(box, w: int, h: int, faces: np.ndarray, used: set):
    """The face of the person in `box` (normalised): its centre within the person's width, in the top part of
    the box; the biggest one if several."""
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    pw, ph = x2 - x1, y2 - y1
    best, size = None, 0.0
    for i, f in enumerate(faces):
        if i in used:
            continue
        cx, cy = (f[0] + f[2]) / 2, (f[1] + f[3]) / 2
        if x1 - 0.05 * pw <= cx <= x2 + 0.05 * pw and y1 - 0.1 * ph <= cy <= y1 + 0.55 * ph:
            fh = f[3] - f[1]
            if fh > size and fh <= 1.2 * pw:
                best, size = i, fh
    return best


def pick_face(boxes, scores, kps, crop_w: float):
    """The face of the person the crop belongs to: the biggest face near the crop's horizontal centre."""
    best, best_key = None, None
    for i in range(len(boxes)):
        cx = (boxes[i][0] + boxes[i][2]) / 2
        off = abs(cx - crop_w / 2) / max(crop_w / 2, 1)
        if off > 0.6:
            continue
        key = (boxes[i][3] - boxes[i][1]) * (1.0 - 0.5 * off) * float(scores[i])
        if best_key is None or key > best_key:
            best, best_key = i, key
    return best


def jpeg(img: np.ndarray, max_side: int, quality: int = 90) -> bytes:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def face_picture(img: np.ndarray, box, margin: float = 0.4) -> np.ndarray:
    """The face with some margin (what a person looks at to recognise someone), from the full frame."""
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(box[0] - margin * bw)), max(0, int(box[1] - margin * bh))
    x2, y2 = min(w, int(box[2] + margin * bw)), min(h, int(box[3] + margin * bh))
    return img[y1:y2, x1:x2]


class FaceWorker:
    def __init__(self, engine, models, gallery, persons=None):
        self.engine, self.models, self.gallery, self.persons = engine, models, gallery, persons
        self.stop = threading.Event()
        self.budget: list[float] = []
        self.revision = -1
        self.person_revision = -1
        self.stats = {"rounds": 0, "faceChecks": 0, "bodyPrints": 0, "newPersons": 0, "errors": 0, "lastError": None,
                      "busyMs": 0.0}

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="face-worker").start()

    def _loop(self):
        rest = ROUND_SEC
        while not self.stop.is_set():
            self.stop.wait(rest)
            try:
                t0 = time.monotonic()
                self.round()
                ms = (time.monotonic() - t0) * 1000
                rest = max(ROUND_SEC, ms / 1000 * REST_PER_BUSY)
                self.stats["busyMs"] = round(self.stats["busyMs"] * 0.95 + ms * 0.05, 2)
            except Exception as e:
                self.stats["errors"] += 1
                if self.stats["lastError"] != str(e):
                    log.exception("face worker round failed")
                self.stats["lastError"] = str(e)

    def _take_budget(self, now: float) -> bool:
        self.budget = [t for t in self.budget if now - t < 1.0]
        if len(self.budget) >= FACE_CHECKS_PER_SEC:
            return False
        self.budget.append(now)
        return True

    @property
    def auto_persons(self) -> bool:
        return self.persons is not None and self.persons.enabled

    def round(self):
        self.stats["rounds"] += 1
        cams = [rt for rt in list(self.engine.cams.values()) if getattr(rt, "faces", None) is not None]
        if self.gallery.revision != self.revision:   # removed people stop being recognised everywhere
            self.revision = self.gallery.revision
            valid = self.gallery.employees()
            for rt in cams:
                rt.faces.purge(valid)
            self.engine.face_registry.purge(valid)
        if self.persons is not None and self.persons.revision != self.person_revision:
            self.person_revision = self.persons.revision
            valid = self.persons.ids()
            for rt in cams:
                rt.faces.purge_persons(valid)
        if self.gallery.size() == 0 and not self.auto_persons:
            return
        for rt in cams:
            snap = rt.face_input
            if snap is None or snap[2] == getattr(rt, "face_done", None):
                continue
            img, tracks, at = snap
            rt.face_done = at
            self.camera(rt, img, tracks, at)

    def detect_frame(self, img, regions=None):
        """Every face in the frame in one pass: the frame is cut into a few overlapping tiles (each fills the
        detector's input), faces are found at once for everyone, then de-duplicated. Boxes / landmarks are in
        full-frame pixels, so faces are aligned from the full-resolution frame."""
        from .face_models import _nms
        h, w = img.shape[:2]
        size = self.models.det_large
        boxes, scores, kps = [], [], []
        for x1, y1, x2, y2 in frame_tiles(w, h):
            if regions is not None and not any(r[0] < x2 and r[2] > x1 and r[1] < y2 and r[3] > y1 for r in regions):
                continue   # nobody waiting for a face check in this tile
            b, sc, k = self.models.detect(img[y1:y2, x1:x2], size)
            if len(b):
                boxes.append(b + [x1, y1, x1, y1])
                kps.append(k + [x1, y1])
                scores.append(sc)
        if not boxes:
            return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 5, 2))
        boxes, scores, kps = np.concatenate(boxes), np.concatenate(scores), np.concatenate(kps)
        keep = _nms(boxes.astype(np.float32), scores.astype(np.float32), 0.4)
        return boxes[keep], scores[keep], kps[keep]

    def camera(self, rt, img, tracks, wall=None):
        now = time.monotonic()
        ft = rt.faces
        persons = [t for t in tracks if t.label == "person" and t.id > 0 and t.conf >= PERSON_MIN_CONF]
        ft.update_tracks(now, persons)
        samples = rt.__dict__.setdefault("face_samples", {})
        for tid in [k for k in samples if k not in ft.tracks]:
            del samples[tid]
        h, w = img.shape[:2]
        due = [t for t in persons if ft.need_face(t.id, now)]
        last = rt.__dict__.get("face_round_at", 0.0)
        if due and now - last >= 1.0 / FACE_ROUNDS_PER_SEC:
            rt.face_round_at = now
            # who needs it most: no identity yet, then a pending match, then the longest unchecked
            due.sort(key=lambda t: (ft.state(t.id).emp is not None and ft.state(t.id).via == "face",
                                    -len(ft.state(t.id).votes), ft.state(t.id).last_check))
            heads = [(t.box[0] * w, t.box[1] * h, t.box[2] * w, (t.box[1] + 0.4 * (t.box[3] - t.box[1])) * h)
                     for t in due]   # where the faces of the people waiting for a check can be
            boxes, scores, kps = self.detect_frame(img, heads)
            used = set()
            faces, owners = [], []
            for t in due:
                i = assign_face(t.box, w, h, boxes, used)
                if i is None:
                    ft.mark_checked(t.id, now)
                    continue
                used.add(i)
                px = float(boxes[i][3] - boxes[i][1])
                if px < MIN_FACE_PX or len(faces) >= MAX_FACES_PER_ROUND:
                    ft.mark_checked(t.id, now, found=px >= MIN_FACE_PX)
                    continue
                aligned = align(img, kps[i])
                sharp = sharpness(aligned)
                if sharp < MIN_SHARP:
                    ft.mark_checked(t.id, now, found=True)
                    continue
                ft.mark_checked(t.id, now, found=True)
                faces.append(aligned)
                owners.append((t, px, yaw_deg(kps[i]), sharp, boxes[i]))
            if faces:
                embs = self.models.embed(faces)
                for (t, px, yaw, sharp, fbox), emb in zip(owners, embs):
                    emp, best, second = self.gallery.match(emb)
                    before = ft.identity(t.id)
                    ft.observe_face(t.id, now, emp, best, second, px, yaw)
                    self._log_check(rt, t.id, emp, best, second, px, yaw)
                    if before and before.get("employeeId") == emp and before.get("via") == "face" \
                            and best >= LEARN_SCORE and best - second >= LEARN_MARGIN and px >= LEARN_PX \
                            and yaw <= LEARN_YAW and sharp >= MIN_SHARP:   # confirmed again, clearly: learn it
                        self.gallery.add_live(emp, emb)
                    employee = emp is not None and best >= MATCH and best - second >= MARGIN
                    if self.auto_persons and not employee:
                        self._person(rt, ft, t, now, emb, px, yaw, sharp, fbox, img, wall)
                self.stats["faceChecks"] += len(faces)
        self._bodies(ft, persons, img, now)

    def _log_check(self, rt, tid, emp, best, second, px, yaw):
        """Last checks per camera, for /health (tuning: are faces big enough, how high do employees score)."""
        recent = rt.__dict__.setdefault("face_recent", deque(maxlen=20))
        recent.append({"trackId": tid, "best": emp, "score": round(float(best), 3), "second": round(float(second), 3),
                       "facePx": int(px), "yaw": round(float(yaw))})

    def _person(self, rt, ft, t, now, emb, px, yaw, sharp, fbox, img, wall):
        """Auto person IDs for faces that are not employees."""
        from .person_registry import MARGIN as PMARGIN, MATCH as PMATCH
        reg = self.persons
        good = px >= QUALITY_FACE_PX and yaw <= QUALITY_YAW and sharp >= SAMPLE_SHARP
        sample = None
        if good:
            h, w = img.shape[:2]
            b = t.box
            body = img[max(0, int(b[1] * h)):min(h, int(b[3] * h)), max(0, int(b[0] * w)):min(w, int(b[2] * w))]
            sample = {"emb": emb, "face": jpeg(face_picture(img, fbox), 200),
                      "body": jpeg(body, 320) if body.size else None, "quality": px * (1 - yaw / 90) * min(1, sharp / 100),
                      "info": {"facePx": int(px), "yaw": round(float(yaw), 1), "sharpness": round(float(sharp), 1)}}
            kept = rt.face_samples.setdefault(t.id, [])
            kept.append(sample)
            kept.sort(key=lambda s: -s["quality"])
            del kept[SAMPLES_KEPT:]
        pid, pb, ps = reg.match(emb)
        if ft.observe_person(t.id, now, pid, pb, ps, PMATCH, PMARGIN):
            st = ft.state(t.id)
            reg.seen(st.person, rt.id, emb if good else None, sample["face"] if sample else None, wall)
            return
        if not ft.needs_new_person(t.id):
            return
        kept = rt.face_samples.get(t.id) or []
        if not kept:
            return
        again, best, second = reg.match(kept[0]["emb"])   # one more look before creating a duplicate
        if again is not None and best >= PMATCH - 0.05 and best - second >= PMARGIN:
            ft.set_person(t.id, again)
            reg.seen(again, rt.id, wall=wall)
            return
        new = reg.create(kept[:3], rt.id, wall)
        if new:
            ft.set_person(t.id, new)
            self.stats["newPersons"] += 1

    def _bodies(self, ft, persons, img, now):
        if self.models.osnet is None:
            return
        h, w = img.shape[:2]
        body = [(t, ft.need_body(t.id, now)) for t in persons]
        body = [(t, k) for t, k in body if k][:BODY_PER_ROUND]
        if not body:
            return
        crops = []
        for t, _ in body:
            bx1, by1 = max(0, int(t.box[0] * w)), max(0, int(t.box[1] * h))
            bx2, by2 = min(w, int(t.box[2] * w)), min(h, int(t.box[3] * h))
            crops.append(img[by1:by2, bx1:bx2] if bx2 - bx1 >= 8 and by2 - by1 >= 16 else None)
        keep = [(t, c) for (t, _), c in zip(body, crops) if c is not None]
        if not keep:
            return
        feats = self.models.body([c for _, c in keep])
        for (t, _), f in zip(keep, feats):
            ft.observe_body(t.id, now, np.asarray(f))
        self.stats["bodyPrints"] += len(keep)
