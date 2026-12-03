"""Employee face list from the cloud (GET /edge/faces) -> face prints on this device.

* The list is fetched on start-up, whenever /edge/config announces a new `faces.version`, and every
  POLL_SEC with If-None-Match (a cheap 304), so a person removed in the portal is gone within ~30 s.
* Photos are cached by checksum in DATA_DIR/faces/photos/ and only new or changed ones are downloaded.
  Removed people / photos lose their photo file and their prints *before* anything new is processed.
* Each photo is checked (one sharp, frontal face of >= 80 px) and turned into a 512-d ArcFace print. Up to
  MAX_PER_PERSON prints per employee plus their mean; stored in faces/gallery.npz with the list version.
* Privacy: photos and prints never leave the device; logs carry only employee / face ids, never names.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ..licensing import atomic_write
from .edge import EdgeDenied, EdgeError, EdgeOffline

log = logging.getLogger(__name__)

POLL_SEC = 30.0
MAX_PER_PERSON = 5
MAX_PHOTO_BYTES = 15 * 1024 * 1024
LIVE_MAX = 10          # live prints kept per employee (how they look on these cameras)
LIVE_SIMILAR = 0.92    # a new live print this close to one already kept adds nothing


class FaceGallery:
    def __init__(self, data_dir: Path, edge=None, licence=None, models=None):
        self.dir = Path(data_dir) / "faces"
        self.photos = self.dir / "photos"
        self.edge, self.licence, self.models = edge, licence, models
        self.lock = threading.RLock()
        self.version: str | None = None          # list version fully processed (reported to the cloud)
        self.list_version: str | None = None     # latest list version received
        self.wanted_version: str | None = None   # announced by /edge/config
        self.people: dict[str, dict] = {}        # employeeId -> {code, name, department, designation}
        self.entries: list[dict] = []            # accepted photos: {faceId, checksum, employeeId}
        self.prints: dict[str, np.ndarray] = {}  # faceId -> 512-d print
        self.rejected: dict[str, dict] = {}      # faceId -> {checksum, reason}
        self.pending = 0                         # photos not processed yet (download failed / no models)
        self.last_error: str | None = None
        self.synced_at: float | None = None
        self._matrix = (np.zeros((0, 512), np.float32), np.zeros(0, np.int64), [])
        self.revision = 0                        # bumps on every change of the matchable set
        self._wake = threading.Event()
        self.stop = threading.Event()
        self.on_list = None                      # callback(list data): the person registry drops named persons
        self.live: dict[str, list[np.ndarray]] = {}   # employeeId -> prints learnt from clear camera matches

    # --- persistence ----------------------------------------------------------------------------------
    def load(self):
        meta_p, npz_p = self.dir / "faces.json", self.dir / "gallery.npz"
        if not meta_p.exists():
            return
        try:
            meta = json.loads(meta_p.read_text())
            prints = {}
            if npz_p.exists():
                with np.load(npz_p, allow_pickle=False) as z:
                    for fid, emb in zip(z["face_ids"].tolist(), z["emb"]):
                        prints[str(fid)] = emb.astype(np.float32)
            with self.lock:
                self.people = meta.get("people") or {}
                self.entries = [e for e in meta.get("entries") or [] if e["faceId"] in prints]
                self.prints = {e["faceId"]: prints[e["faceId"]] for e in self.entries}
                self.rejected = meta.get("rejected") or {}
                self.version = meta.get("version")
                self.list_version = self.version
                self._rebuild()
            self._load_live()
            log.info("face gallery loaded", extra={"version": self.version, "people": self.people_loaded(),
                                                   "embeddings": len(self.entries)})
        except Exception:
            log.exception("face gallery cache unreadable; it will be rebuilt from the cloud")

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        ids = [e["faceId"] for e in self.entries]
        emb = np.stack([self.prints[i] for i in ids]) if ids else np.zeros((0, 512), np.float32)
        tmp = self.dir / "gallery.tmp.npz"
        np.savez(tmp, version=np.array(self.version or ""), face_ids=np.array(ids, dtype=str),
                 employee_ids=np.array([e["employeeId"] for e in self.entries], dtype=str), emb=emb)
        tmp.chmod(0o600)
        tmp.replace(self.dir / "gallery.npz")
        atomic_write(self.dir / "faces.json", json.dumps({
            "version": self.version, "people": self.people, "entries": self.entries,
            "rejected": self.rejected}).encode())

    # --- live prints: each employee as the cameras see them ------------------------------------------------
    def _load_live(self):
        p = self.dir / "live.npz"
        if not p.exists():
            return
        try:
            with np.load(p, allow_pickle=False) as z:
                live: dict[str, list] = {}
                for emp, emb in zip(z["employee_ids"].tolist(), z["emb"]):
                    live.setdefault(str(emp), []).append(emb.astype(np.float32))
            with self.lock:
                self.live = live
                self._rebuild()
        except Exception:
            log.exception("live face prints unreadable; starting without them")

    def _save_live(self):
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        emps = [e for e, v in self.live.items() for _ in v]
        emb = np.stack([x for v in self.live.values() for x in v]) if emps else np.zeros((0, 512), np.float32)
        tmp = self.dir / "live.tmp.npz"
        np.savez(tmp, employee_ids=np.array(emps, dtype=str), emb=emb)
        tmp.chmod(0o600)
        tmp.replace(self.dir / "live.npz")

    def add_live(self, emp: str, emb: np.ndarray) -> bool:
        """A clear camera match of an employee (already identified on the track): keep the print, so later
        sightings match how they look on these cameras (angle, light, distance), not only the portal photo."""
        emb = (emb / (np.linalg.norm(emb) + 1e-9)).astype(np.float32)
        with self.lock:
            if emp not in self.employees():
                return False
            own = [self.prints[e["faceId"]] for e in self.entries if e["employeeId"] == emp] + self.live.get(emp, [])
            if own and float(np.max(np.stack(own) @ emb)) >= LIVE_SIMILAR:
                return False
            self.live[emp] = (self.live.get(emp, []) + [emb])[-LIVE_MAX:]
            self._rebuild()
            try:
                self._save_live()
            except Exception:
                log.exception("could not save live face prints")
        log.info("face print learnt from camera", extra={"employeeId": emp, "livePrints": len(self.live[emp])})
        return True

    def wipe(self):
        """Licence removed: everything about the company's employees is deleted."""
        with self.lock:
            self.people, self.entries, self.prints, self.rejected = {}, [], {}, {}
            self.live = {}
            self.version = self.list_version = self.wanted_version = None
            self._rebuild()
            for p in list(self.photos.glob("*")) if self.photos.exists() else []:
                p.unlink(missing_ok=True)
            for name in ("faces.json", "gallery.npz", "live.npz"):
                (self.dir / name).unlink(missing_ok=True)
        log.warning("face gallery wiped")

    # --- matching -------------------------------------------------------------------------------------
    def _rebuild(self):
        """Matrix of every print plus each employee's mean print; row owner = index into the employee list."""
        emps = sorted({e["employeeId"] for e in self.entries})
        idx = {e: i for i, e in enumerate(emps)}
        rows, owner = [], []
        for e in self.entries:
            rows.append(self.prints[e["faceId"]])
            owner.append(idx[e["employeeId"]])
        kept = {e: v for e, v in self.live.items() if e in idx}       # removed employees: forgotten, on disk too
        if len(kept) != len(self.live):
            self.live = kept
            try:
                self._save_live()
            except Exception:
                log.exception("could not save live face prints")
        for emp, vs in self.live.items():
            rows += vs
            owner += [idx[emp]] * len(vs)
        for emp in emps:
            vs = [self.prints[e["faceId"]] for e in self.entries if e["employeeId"] == emp]
            if len(vs) > 1:
                m = np.mean(vs, axis=0)
                rows.append(m / (np.linalg.norm(m) + 1e-9))
                owner.append(idx[emp])
        mat = np.stack(rows).astype(np.float32) if rows else np.zeros((0, 512), np.float32)
        self._matrix = (mat, np.array(owner, np.int64), emps)
        self.revision += 1

    def match(self, emb: np.ndarray) -> tuple[str | None, float, float]:
        """(best employee, best score, second-best *other* employee's score); scores are cosine."""
        mat, owner, emps = self._matrix
        if not emps:
            return None, 0.0, 0.0
        sims = mat @ emb.astype(np.float32)
        per = np.full(len(emps), -1.0, np.float32)
        np.maximum.at(per, owner, sims)
        order = np.argsort(per)[::-1]
        best = float(per[order[0]])
        second = float(per[order[1]]) if len(order) > 1 else 0.0
        return emps[order[0]], best, max(second, 0.0)

    def size(self) -> int:
        return len(self._matrix[2])

    def employees(self) -> set[str]:
        return set(self._matrix[2])

    def person(self, emp: str) -> dict:
        return self.people.get(emp) or {}

    def people_loaded(self) -> int:
        return len({e["employeeId"] for e in self.entries})

    # --- sync ---------------------------------------------------------------------------------------
    def notify(self, version: str | None):
        """/edge/config announced the list version."""
        if version and version != self.version:
            self.wanted_version = version
            self._wake.set()

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="face-gallery").start()

    def _loop(self):
        while not self.stop.is_set():
            if self.edge is not None and (self.licence is None or self.licence.is_valid()):
                try:
                    self.sync()
                except Exception:
                    log.exception("face list sync failed")
            self._wake.wait(POLL_SEC)
            self._wake.clear()

    def sync(self) -> bool:
        complete = self.version is not None and self.version == self.list_version and not self.pending
        hdr = {"If-None-Match": f'"{self.version}"'} if complete else {}
        try:
            status, data, _ = self.edge.get("/faces", headers=hdr)
        except (EdgeOffline, EdgeDenied, EdgeError) as e:
            self.last_error = e.message
            return False
        self.synced_at = time.time()
        self.last_error = None
        if status == 304 or not isinstance(data, dict):
            return False
        self.apply(data)
        return True

    def _photo_path(self, face_id: str, checksum: str) -> Path:
        safe = "".join(ch for ch in f"{face_id}_{checksum[:16]}" if ch.isalnum() or ch in "_-")
        return self.photos / f"{safe}.jpg"

    def _download(self, url: str) -> bytes:
        return self.edge.get_bytes(url, max_bytes=MAX_PHOTO_BYTES)

    def apply(self, data: dict):
        version = data.get("version")
        if self.on_list is not None:
            try:
                self.on_list(data)
            except Exception:
                log.exception("face list callback failed")
        wanted: dict[str, dict] = {}               # faceId -> {checksum, employeeId, url}
        people = {}
        for p in data.get("people") or []:
            emp = p.get("employeeId")
            if not emp:
                continue
            people[emp] = {k: p.get(k) for k in ("code", "name", "department", "designation")}
            for f in (p.get("faces") or []):
                if f.get("id") and f.get("checksum"):
                    wanted[f["id"]] = {"checksum": str(f["checksum"]).lower(), "employeeId": emp, "url": f.get("url")}
        # 1) removals first: people / photos that left the list stop being recognised right now
        with self.lock:
            before = len(self.entries)
            self.entries = [e for e in self.entries if e["faceId"] in wanted
                            and wanted[e["faceId"]]["checksum"] == e["checksum"]
                            and wanted[e["faceId"]]["employeeId"] == e["employeeId"]]
            self.prints = {e["faceId"]: self.prints[e["faceId"]] for e in self.entries}
            self.rejected = {k: v for k, v in self.rejected.items()
                             if k in wanted and wanted[k]["checksum"] == v.get("checksum")}
            self.people = people
            self.list_version = version
            self._rebuild()
            self._save()
        keep = {self._photo_path(fid, w["checksum"]).name for fid, w in wanted.items()}
        if self.photos.exists():
            for p in self.photos.glob("*"):
                if p.name not in keep:
                    p.unlink(missing_ok=True)
        if before != len(self.entries):
            log.info("faces removed", extra={"removed": before - len(self.entries)})
        # 2) additions: new or changed photos
        self.photos.mkdir(parents=True, exist_ok=True, mode=0o700)
        pending = 0
        known = {e["faceId"] for e in self.entries} | set(self.rejected)
        per_person = {}
        for e in self.entries:
            per_person[e["employeeId"]] = per_person.get(e["employeeId"], 0) + 1
        for fid, w in wanted.items():
            if fid in known:
                continue
            if per_person.get(w["employeeId"], 0) >= MAX_PER_PERSON:
                continue
            path = self._photo_path(fid, w["checksum"])
            try:
                if path.exists():
                    raw = path.read_bytes()
                else:
                    raw = self._download(w["url"] or f"/faces/{fid}")
                    if hashlib.sha256(raw).hexdigest() != w["checksum"]:
                        log.warning("photo checksum differs from the list", extra={"faceId": fid})
                    path.write_bytes(raw)
                    path.chmod(0o600)
            except (EdgeOffline, EdgeDenied, EdgeError) as e:
                pending += 1
                self.last_error = f"photo {fid}: {e.message}"
                continue
            if self.models is None:
                pending += 1
                continue
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                emb, reason, info = None, "not an image", {}
            else:
                emb, reason, info = self.models.photo_print(img)
            with self.lock:
                if emb is None:
                    self.rejected[fid] = {"checksum": w["checksum"], "reason": reason}
                    log.info("face photo rejected", extra={"faceId": fid, "employeeId": w["employeeId"],
                                                           "reason": reason, **info})
                else:
                    self.entries.append({"faceId": fid, "checksum": w["checksum"], "employeeId": w["employeeId"]})
                    self.prints[fid] = emb
                    per_person[w["employeeId"]] = per_person.get(w["employeeId"], 0) + 1
        with self.lock:
            self.pending = pending
            self.version = version if not pending else None
            self._rebuild()
            self._save()
        log.info("face list applied", extra={"version": version, "people": self.people_loaded(),
                                             "embeddings": len(self.entries), "rejected": len(self.rejected),
                                             "pending": pending})

    def health(self) -> dict:
        with self.lock:
            return {"version": self.version, "people": self.people_loaded(), "embeddings": len(self.entries),
                    "livePrints": sum(len(v) for v in self.live.values()),
                    "rejected": [{"faceId": k, "reason": v["reason"]} for k, v in self.rejected.items()][:100],
                    **({"pending": self.pending} if self.pending else {})}
