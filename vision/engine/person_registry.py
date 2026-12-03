"""Auto person IDs: every person whose face is seen clearly and who is not on the employee face list gets a
permanent ID (`per_` + 16 hex) the first time, and keeps it whenever they come back. The cloud receives each new
person (face + body pictures, POST /edge/persons) so someone can put a name on them there; once the cloud lists
that person under an employee (/edge/faces `people[].personIds`), the local record is deleted and the employee's
own recognition takes over.

Stored in DATA_DIR/faces/persons/: persons.json (ids, times, cameras), prints.npz (ArcFace prints, up to
MAX_PRINTS per person) and <id>/face_N.jpg, body.jpg. Owner-only files. People not seen for RETENTION_DAYS and
not named in the cloud are deleted.
"""
from __future__ import annotations

import base64
import json
import logging
import secrets
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from ..licensing import atomic_write
from .edge import EdgeDenied, EdgeError, EdgeOffline

log = logging.getLogger(__name__)

MATCH, MARGIN = 0.50, 0.08      # stricter than employees: these prints come from CCTV, not enrolment photos
MAX_PRINTS = 5
NEW_PRINT_BELOW = 0.85          # keep another print of a person only if it adds a new look (pose / light)
MAX_PERSONS = 3000
RETENTION_DAYS = 30
UPLOAD_EVERY = 10.0
UPLOAD_RETRY = 300.0            # after an error (e.g. the cloud doesn't have the endpoint yet)
UPLOAD_BATCH = 5


def new_id() -> str:
    return "per_" + secrets.token_hex(8)


class PersonRegistry:
    def __init__(self, data_dir: Path, edge=None, licence=None, enabled: bool = True):
        self.dir = Path(data_dir) / "faces" / "persons"
        self.edge, self.licence, self.enabled = edge, licence, enabled
        self.lock = threading.RLock()
        self.persons: dict[str, dict] = {}      # id -> {createdAt, lastSeenAt, cameraId, faces, uploaded, ...}
        self.prints: dict[str, list[np.ndarray]] = {}
        self._matrix = (np.zeros((0, 512), np.float32), np.zeros(0, np.int64), [])
        self.revision = 0
        self.last_error: str | None = None
        self.uploaded_total = 0
        self._next_upload = 0.0
        self.stop = threading.Event()

    # --- persistence ----------------------------------------------------------------------------------
    def load(self):
        meta = self.dir / "persons.json"
        if not meta.exists():
            return
        try:
            persons = json.loads(meta.read_text())
            prints: dict[str, list] = {}
            npz = self.dir / "prints.npz"
            if npz.exists():
                with np.load(npz, allow_pickle=False) as z:
                    for pid, emb in zip(z["ids"].tolist(), z["emb"]):
                        prints.setdefault(str(pid), []).append(emb.astype(np.float32))
            with self.lock:
                self.persons = {k: v for k, v in persons.items() if k in prints}
                self.prints = {k: prints[k] for k in self.persons}
                self._rebuild()
            log.info("person registry loaded", extra={"persons": len(self.persons)})
        except Exception:
            log.exception("person registry unreadable; starting empty")

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        ids, rows = [], []
        for pid, vs in self.prints.items():
            for v in vs:
                ids.append(pid)
                rows.append(v)
        tmp = self.dir / "prints.tmp.npz"
        np.savez(tmp, ids=np.array(ids, dtype=str),
                 emb=np.stack(rows).astype(np.float32) if rows else np.zeros((0, 512), np.float32))
        tmp.chmod(0o600)
        tmp.replace(self.dir / "prints.npz")
        atomic_write(self.dir / "persons.json", json.dumps(self.persons).encode())

    def _rebuild(self):
        pids = sorted(self.prints)
        rows, owner = [], []
        for i, pid in enumerate(pids):
            for v in self.prints[pid]:
                rows.append(v)
                owner.append(i)
        self._matrix = (np.stack(rows).astype(np.float32) if rows else np.zeros((0, 512), np.float32),
                        np.array(owner, np.int64), pids)
        self.revision += 1

    # --- matching / creating ----------------------------------------------------------------------------
    def match(self, emb: np.ndarray) -> tuple[str | None, float, float]:
        mat, owner, pids = self._matrix
        if not pids:
            return None, 0.0, 0.0
        sims = mat @ emb.astype(np.float32)
        per = np.full(len(pids), -1.0, np.float32)
        np.maximum.at(per, owner, sims)
        order = np.argsort(per)[::-1]
        second = float(per[order[1]]) if len(order) > 1 else 0.0
        return pids[order[0]], float(per[order[0]]), max(second, 0.0)

    def ids(self) -> set[str]:
        return set(self._matrix[2])

    def create(self, samples: list[dict], camera_id: str, wall: float | None = None) -> str | None:
        """samples: [{emb, face (jpeg bytes), body (jpeg bytes|None), info}] of one track, best first."""
        if not self.enabled or not samples:
            return None
        wall = time.time() if wall is None else wall
        pid = new_id()
        with self.lock:
            if len(self.persons) >= MAX_PERSONS:
                self._evict_oldest()
            folder = self.dir / pid
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            prints = []
            for i, s in enumerate(samples[:MAX_PRINTS]):
                prints.append(s["emb"].astype(np.float32))
                self._write(folder / f"face_{i + 1}.jpg", s["face"])
            body = next((s["body"] for s in samples if s.get("body")), None)
            if body:
                self._write(folder / "body.jpg", body)
            self.persons[pid] = {"createdAt": wall, "lastSeenAt": wall, "cameraId": camera_id,
                                 "cameras": [camera_id], "faces": len(prints), "uploaded": False,
                                 "info": [s.get("info") or {} for s in samples[:MAX_PRINTS]]}
            self.prints[pid] = prints
            self._rebuild()
            self._save()
        log.info("new person saved", extra={"personId": pid, "camera": camera_id, "faces": len(prints)})
        return pid

    def seen(self, pid: str, camera_id: str, emb: np.ndarray | None = None, face: bytes | None = None,
             wall: float | None = None):
        """A known person was seen again: last-seen time, and a new print if it adds a new look."""
        with self.lock:
            p = self.persons.get(pid)
            if p is None:
                return
            p["lastSeenAt"] = time.time() if wall is None else wall
            if camera_id not in p["cameras"]:
                p["cameras"].append(camera_id)
            vs = self.prints[pid]
            if emb is not None and face and len(vs) < MAX_PRINTS and max(float(v @ emb) for v in vs) < NEW_PRINT_BELOW:
                vs.append(emb.astype(np.float32))
                p["faces"] = len(vs)
                self._write(self.dir / pid / f"face_{len(vs)}.jpg", face)
                p["uploaded"] = False          # the cloud gets the extra picture too
                self._rebuild()
                self._save()

    @staticmethod
    def _write(path: Path, data: bytes):
        path.write_bytes(data)
        path.chmod(0o600)

    def remove(self, pids, reason: str):
        with self.lock:
            gone = [p for p in pids if p in self.persons]
            for pid in gone:
                self.persons.pop(pid, None)
                self.prints.pop(pid, None)
                shutil.rmtree(self.dir / pid, ignore_errors=True)
            if gone:
                self._rebuild()
                self._save()
        if gone:
            log.info("persons removed", extra={"count": len(gone), "reason": reason})

    def _evict_oldest(self):
        oldest = sorted(self.persons, key=lambda k: self.persons[k]["lastSeenAt"])[:max(1, MAX_PERSONS // 20)]
        self.remove(oldest, "registry full")

    def prune(self, now: float | None = None):
        now = time.time() if now is None else now
        old = [k for k, v in self.persons.items() if now - v["lastSeenAt"] > RETENTION_DAYS * 86400]
        self.remove(old, f"not seen for {RETENTION_DAYS} days")

    def apply_face_list(self, data: dict):
        """The cloud named some persons (they are employees now) or deleted them."""
        named = [pid for p in data.get("people") or [] for pid in (p.get("personIds") or [])]
        removed = list(data.get("removedPersonIds") or [])
        if named:
            self.remove(named, "named in the cloud")
        if removed:
            self.remove(removed, "deleted in the cloud")

    def wipe(self):
        with self.lock:
            self.persons, self.prints = {}, {}
            self._rebuild()
            shutil.rmtree(self.dir, ignore_errors=True)

    # --- upload to the cloud ------------------------------------------------------------------------------
    def payload(self, pid: str) -> dict:
        p = self.persons[pid]
        folder = self.dir / pid
        faces, infos = [], p.get("info") or []
        for i in range(1, p["faces"] + 1):
            f = folder / f"face_{i}.jpg"
            if f.exists():
                faces.append({"index": i, "image": base64.b64encode(f.read_bytes()).decode(),
                              **(infos[i - 1] if i - 1 < len(infos) else {})})
        body = folder / "body.jpg"
        iso = lambda t: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))
        return {"personId": pid, "firstSeenAt": iso(p["createdAt"]), "lastSeenAt": iso(p["lastSeenAt"]),
                "cameraId": p["cameraId"], "cameraIds": p["cameras"], "faces": faces,
                "body": base64.b64encode(body.read_bytes()).decode() if body.exists() else None}

    def upload_once(self) -> int:
        if self.edge is None or not self.enabled:
            return 0
        pending = [k for k, v in self.persons.items() if not v["uploaded"]][:UPLOAD_BATCH]
        if not pending:
            return 0
        try:
            self.edge.post("/persons", {"persons": [self.payload(k) for k in pending]}, timeout=60)
        except (EdgeOffline, EdgeDenied, EdgeError) as e:
            self.last_error = f"{getattr(e, 'status', '')} {e.message}".strip()
            self._next_upload = time.time() + UPLOAD_RETRY
            return 0
        with self.lock:
            for k in pending:
                if k in self.persons:
                    self.persons[k]["uploaded"] = True
            self._save()
        self.last_error = None
        self.uploaded_total += len(pending)
        return len(pending)

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="person-upload").start()

    def _loop(self):
        last_prune = 0.0
        while not self.stop.is_set():
            self.stop.wait(UPLOAD_EVERY)
            try:
                if time.time() - last_prune > 3600:
                    self.prune()
                    last_prune = time.time()
                if (self.licence is None or self.licence.is_valid()) and time.time() >= self._next_upload:
                    while self.upload_once() == UPLOAD_BATCH:
                        pass
            except Exception:
                log.exception("person upload failed")

    def health(self) -> dict:
        with self.lock:
            return {"enabled": self.enabled, "persons": len(self.persons),
                    "waitingUpload": sum(1 for v in self.persons.values() if not v["uploaded"]),
                    "uploaded": self.uploaded_total, "lastError": self.last_error}
