"""Employee identities on person tracks: face votes lock an AI ID (`emp_…`) onto a track, body re-ID carries it
through lost tracks, and people with clear faces that match nobody become "Unknown".

Rules (all thresholds below):
* a face check runs on a track with no identity at most every CHECK_EVERY s, on an identified one every
  RECHECK_EVERY s; faces under MIN_FACE_PX are not checked;
* match = best employee (max over their prints) >= MATCH and best - second >= MARGIN; the identity locks at once
  on one clear match (>= STRONG, ahead by >= STRONG_MARGIN), otherwise when the same employee matches VOTES times
  within VOTE_WINDOW s;
* once locked it stays on the track; it switches only when another employee matches SWITCH_RUN checks in a row
  with >= SWITCH_SCORE;
* one employee, one track per camera: the track with the higher mean face score keeps it;
* body prints (OSNet) are taken every BODY_EVERY s while the face identifies the track. A new track on the same
  camera within SAME_CAM_SEC (same spot on the same camera: SEAT_SEC; same floor: SAME_FLOOR_SEC) of an identified track ending inherits it when the body
  matches (>= BODY_MATCH) and the position is plausible; such identities are `via: "body"` until a face confirms;
* unknown = UNKNOWN_CHECKS good checks (face >= QUALITY_FACE_PX, near frontal) and not a single match.
Never guess: an identity that isn't locked is never reported.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

MATCH, MARGIN = 0.45, 0.08
VOTES, VOTE_WINDOW = 2, 6.0
STRONG, STRONG_MARGIN = 0.60, 0.15   # one match this clear names the person at once (0.55 mixed up a 1-photo employee)
SWITCH_SCORE, SWITCH_RUN = 0.50, 3
CHECK_EVERY, RECHECK_EVERY, UNKNOWN_CHECK_EVERY = 0.2, 10.0, 1.0
NO_FACE_BACKOFF, NO_FACE_EVERY = 5, 1.0   # after 5 checks in a row without a face (back turned): every 1 s
PERSON_VOTES = 2                          # auto person IDs: 2 matches within VOTE_WINDOW
MIN_FACE_PX, QUALITY_FACE_PX, QUALITY_YAW, MATCH_YAW = 50, 80, 30.0, 45.0
UNKNOWN_CHECKS = 3
BODY_EVERY, BODY_KEEP, BODY_MATCH, BODY_MARGIN = 2.0, 5, 0.70, 0.05
SAME_CAM_SEC, SAME_FLOOR_SEC = 30.0, 60.0
SEAT_SEC, SEAT_DIST = 900.0, 0.06   # same spot on the same camera (a seated person whose track broke): up to 15 min
RESTORE_WINDOW, RESTORE_EVERY = 15.0, 1.0
ENDED_AFTER = 4.0             # s without the track: it has ended (longer than ByteTrack keeps a lost track)
CONFLICT_HOLD = 10.0          # a track that lost an employee to another track can't take them back for this long
HISTORY_SEC, HISTORY_MAX = 4 * 3600, 3000


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


@dataclass
class TrackIdentity:
    tid: int
    first_seen: float
    last_seen: float
    box: tuple
    emp: str | None = None
    via: str | None = None
    scores: list = field(default_factory=list)
    votes: deque = field(default_factory=deque)
    last_check: float = -1e9
    checks: int = 0               # good face checks (unknown needs UNKNOWN_CHECKS of them)
    matched: int = 0              # checks that matched someone
    unknown: bool = False
    switch: tuple = (None, 0)
    body: list = field(default_factory=list)
    body_at: float = -1e9
    restore_at: float = -1e9
    excluded: dict = field(default_factory=dict)
    locked_at: float | None = None
    person: str | None = None     # auto person ID (per_…) of someone not on the employee list
    pvotes: deque = field(default_factory=deque)
    misses: int = 0               # face checks in a row that found no usable face

    def face_score(self) -> float:
        s = self.scores[-20:]
        return float(sum(s) / len(s)) if s else 0.0


class LostRegistry:
    """Identified tracks that ended recently (all cameras): candidates for body re-ID."""

    def __init__(self):
        self.items: list[dict] = []
        self.lock = threading.Lock()

    def add(self, emp, feats, camera, floor, box, at):
        with self.lock:
            self.items = [i for i in self.items if not (i["emp"] == emp and i["camera"] == camera)]
            self.items.append({"emp": emp, "feats": np.stack(feats), "camera": camera, "floor": floor,
                               "box": box, "at": at})

    def candidates(self, camera, floor, now, box) -> list[dict]:
        out = []
        with self.lock:
            self.items = [i for i in self.items if now - i["at"] <= max(SAME_FLOOR_SEC, SEAT_SEC)]
            for i in self.items:
                dt = now - i["at"]
                if i["camera"] == camera:
                    (ax, ay), (bx, by) = _centre(i["box"]), _centre(box)
                    d = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                    if dt <= SAME_CAM_SEC and d <= min(0.6, 0.15 + 0.03 * dt):
                        out.append(i)
                    elif dt <= SEAT_SEC and d <= SEAT_DIST:   # still (or back) at the same seat
                        out.append(i)
                elif floor and i["floor"] == floor and dt <= SAME_FLOOR_SEC:
                    out.append(i)
        return out

    def remove(self, item):
        with self.lock:
            self.items = [i for i in self.items if i is not item]

    def purge(self, valid: set):
        with self.lock:
            self.items = [i for i in self.items if i["emp"] in valid]


class IdentityTracker:
    """Per camera. Mutated by the face worker, read by the engine (events, live labels): guarded by a lock."""

    def __init__(self, camera_id: str, floor: str | None, registry: LostRegistry, people=None):
        self.camera_id, self.floor, self.registry = camera_id, floor, registry
        self.people = people or (lambda emp: {})      # employeeId -> {code, name, ...}
        self.tracks: dict[int, TrackIdentity] = {}
        self.history: OrderedDict[int, dict] = OrderedDict()   # ended tracks: their identity (late events)
        self.lock = threading.RLock()
        self.now = 0.0                                   # clock of the latest update (monotonic seconds)
        self.stats = {"faceChecks": 0, "matches": 0, "locks": 0, "bodyRestores": 0, "unknown": 0, "switches": 0}

    # --- track lifecycle ------------------------------------------------------------------------------
    def update_tracks(self, now: float, persons: list):
        with self.lock:
            self.now = now
            for t in persons:
                st = self.tracks.get(t.id)
                if st is None:
                    st = self.tracks[t.id] = TrackIdentity(t.id, now, now, t.box)
                    old = self.history.get(t.id)
                    if old and now - old["endedAt"] <= SAME_CAM_SEC:   # the tracker revived the same track
                        if old.get("employeeId"):
                            st.emp, st.via = old["employeeId"], old.get("via")
                            st.scores = [old["faceScore"]] if old.get("faceScore") is not None else []
                            st.locked_at = now
                        elif old.get("personId"):                      # an auto person ID (not an employee)
                            st.person = old["personId"]
                st.last_seen, st.box = now, t.box
            for tid, st in list(self.tracks.items()):
                if now - st.last_seen > ENDED_AFTER:
                    self._end(tid, st)

    def _end(self, tid, st: TrackIdentity):
        del self.tracks[tid]
        if st.emp or st.person:
            self.history[tid] = {**self._public(st), "endedAt": st.last_seen}
            while len(self.history) > HISTORY_MAX:
                self.history.popitem(last=False)
        if st.emp:
            if st.body:
                self.registry.add(st.emp, st.body, self.camera_id, self.floor, st.box, st.last_seen)

    # --- what to check --------------------------------------------------------------------------------
    def need_face(self, tid: int, now: float) -> bool:
        st = self.tracks.get(tid)
        if st is None:
            return False
        if st.emp and st.via == "face":
            return now - st.last_check >= RECHECK_EVERY
        if st.unknown or st.person:
            return now - st.last_check >= UNKNOWN_CHECK_EVERY
        if st.misses >= NO_FACE_BACKOFF:
            return now - st.last_check >= NO_FACE_EVERY
        return now - st.last_check >= CHECK_EVERY

    def mark_checked(self, tid: int, now: float, found: bool = False):
        st = self.tracks.get(tid)
        if st is not None:
            st.last_check = now
            st.misses = 0 if found else st.misses + 1

    def need_body(self, tid: int, now: float) -> str | None:
        """"keep" (store the identified person's body print) or "restore" (try body re-ID), or None."""
        st = self.tracks.get(tid)
        if st is None:
            return None
        if st.emp and st.via == "face":
            return "keep" if now - st.body_at >= BODY_EVERY else None
        if st.emp is None and not st.unknown and now - st.first_seen <= RESTORE_WINDOW \
                and now - st.restore_at >= RESTORE_EVERY:
            return "restore" if self.registry.candidates(self.camera_id, self.floor, now, st.box) else None
        return None

    # --- observations ---------------------------------------------------------------------------------
    def observe_face(self, tid: int, now: float, emp: str | None, best: float, second: float, face_px: float,
                     yaw: float):
        with self.lock:
            st = self.tracks.get(tid)
            if st is None:
                return
            st.last_check = now
            st.misses = 0
            self.stats["faceChecks"] += 1
            if yaw > MATCH_YAW:
                return                          # a half-profile proves nothing either way
            good = face_px >= QUALITY_FACE_PX and yaw <= QUALITY_YAW
            ok = emp is not None and best >= MATCH and best - second >= MARGIN and st.excluded.get(emp, 0) <= now
            if good:
                st.checks += 1
            if ok:
                st.matched += 1
                self.stats["matches"] += 1
            if st.emp and st.via == "face":
                if ok and emp == st.emp:
                    st.scores.append(best)
                    st.switch = (None, 0)
                elif ok and best >= SWITCH_SCORE:
                    run = st.switch[1] + 1 if st.switch[0] == emp else 1
                    st.switch = (emp, run)
                    if run >= SWITCH_RUN:
                        self.stats["switches"] += 1
                        log.info("identity switched", extra={"camera": self.camera_id, "trackId": tid,
                                                             "from": st.emp, "to": emp})
                        self._lock(st, emp, "face", [best], now)
                else:
                    st.switch = (None, 0)
                return
            if ok:
                st.votes.append((now, emp, best))
                while st.votes and now - st.votes[0][0] > VOTE_WINDOW:
                    st.votes.popleft()
                same = [v[2] for v in st.votes if v[1] == emp]
                if len(same) >= VOTES or (best >= STRONG and best - second >= STRONG_MARGIN):
                    self._lock(st, emp, "face", same, now)
            elif good and st.emp is None and st.matched == 0 and st.checks >= UNKNOWN_CHECKS and not st.unknown:
                st.unknown = True
                self.stats["unknown"] += 1

    def observe_person(self, tid: int, now: float, pid: str | None, best: float, second: float, match: float,
                       margin: float) -> bool:
        """A face that matched no employee, compared with the auto-saved persons. True when the track has a
        person ID afterwards."""
        with self.lock:
            st = self.tracks.get(tid)
            if st is None:
                return False
            if st.person or st.emp:
                return bool(st.person)
            if pid is None or best < match or best - second < margin:
                return False
            st.pvotes.append((now, pid))
            while st.pvotes and now - st.pvotes[0][0] > VOTE_WINDOW:
                st.pvotes.popleft()
            if sum(1 for v in st.pvotes if v[1] == pid) >= PERSON_VOTES:
                self.set_person(tid, pid)
            return bool(st.person)

    def set_person(self, tid: int, pid: str):
        with self.lock:
            st = self.tracks.get(tid)
            if st is None:
                return
            for other in self.tracks.values():     # one person, one track
                if other is not st and other.person == pid:
                    other.person = None
            st.person = pid
            st.pvotes.clear()

    def needs_new_person(self, tid: int) -> bool:
        """Unknown (clear faces, no employee) and no saved person matched: save them as a new person."""
        st = self.tracks.get(tid)
        return st is not None and st.unknown and not st.emp and not st.person

    def purge_persons(self, valid: set):
        with self.lock:
            for st in self.tracks.values():
                if st.person and st.person not in valid:
                    st.person = None
            for tid in [t for t, h in self.history.items() if h.get("personId") and h["personId"] not in valid
                        and not h.get("employeeId")]:
                del self.history[tid]

    def observe_body(self, tid: int, now: float, feat: np.ndarray, active_elsewhere: set | None = None):
        with self.lock:
            st = self.tracks.get(tid)
            if st is None:
                return
            if st.emp and st.via == "face":
                st.body = (st.body + [feat])[-BODY_KEEP:]
                st.body_at = now
                return
            st.restore_at = now
            here = {s.emp for s in self.tracks.values() if s.emp}
            scored: dict[str, tuple[float, dict]] = {}
            for c in self.registry.candidates(self.camera_id, self.floor, now, st.box):
                if c["emp"] in here or st.excluded.get(c["emp"], 0) > now:
                    continue
                s = float((c["feats"] @ feat).max())
                if c["emp"] not in scored or s > scored[c["emp"]][0]:
                    scored[c["emp"]] = (s, c)
            if not scored:
                return
            ranked = sorted(scored.items(), key=lambda kv: -kv[1][0])
            emp, (best, item) = ranked[0]
            second = ranked[1][1][0] if len(ranked) > 1 else 0.0
            if best >= BODY_MATCH and best - second >= BODY_MARGIN:
                self.registry.remove(item)
                self.stats["bodyRestores"] += 1
                self._lock(st, emp, "body", [], now)
                st.body = list(item["feats"])[-BODY_KEEP:]
                log.info("identity restored by body", extra={"camera": self.camera_id, "trackId": tid,
                                                             "employeeId": emp, "score": round(best, 3)})

    def _lock(self, st: TrackIdentity, emp: str, via: str, scores: list, now: float):
        st.emp, st.via, st.scores = emp, via, list(scores)
        st.votes.clear()
        st.switch = (None, 0)
        st.unknown = False
        st.locked_at = now
        if via == "face":
            self.stats["locks"] += 1
            log.info("identity locked", extra={"camera": self.camera_id, "trackId": st.tid, "employeeId": emp,
                                               "score": round(st.face_score(), 3)})
        for other in self.tracks.values():   # one employee, one track (per camera)
            if other is st or other.emp != emp:
                continue
            loser = other if (st.face_score(), st.via == "face") >= (other.face_score(), other.via == "face") else st
            loser.emp, loser.via, loser.scores = None, None, []
            loser.excluded[emp] = now + CONFLICT_HOLD
            loser.votes.clear()
            if loser is st:
                break

    def purge(self, valid: set):
        """People removed from the face list (or recognition turned off) are never reported again."""
        with self.lock:
            for st in self.tracks.values():
                if st.emp and st.emp not in valid:
                    st.emp, st.via, st.scores, st.matched, st.checks = None, None, [], 0, 0
                    st.votes.clear()
                    st.body = []
                st.votes = deque(v for v in st.votes if v[1] in valid)
            for tid in [t for t, h in self.history.items() if h.get("employeeId") and h["employeeId"] not in valid]:
                del self.history[tid]

    # --- read side ------------------------------------------------------------------------------------
    def _public(self, st: TrackIdentity) -> dict:
        p = self.people(st.emp) or {}
        if not st.emp:
            return {"personId": st.person, "trackId": st.tid}
        return {"employeeId": st.emp, "employeeCode": p.get("code"), "trackId": st.tid,
                "faceScore": round(st.face_score(), 3) if st.scores else None, "via": st.via}

    def identity(self, tid) -> dict | None:
        """Locked identity of a live or recently ended track, for event details."""
        if tid is None:
            return None
        with self.lock:
            w = self.who(tid)
            return w if w and w.get("employeeId") else None

    def who(self, tid) -> dict | None:
        """Employee identity, or {"personId", "trackId"} of an auto-saved person, or None."""
        if tid is None:
            return None
        with self.lock:
            st = self.tracks.get(tid)
            if st is not None:
                return self._public(st) if st.emp or st.person else None
            h = self.history.get(tid)
            if h and self.now - h["endedAt"] <= HISTORY_SEC:
                return {k: v for k, v in h.items() if k != "endedAt"}
            return None

    def state(self, tid) -> TrackIdentity | None:
        return self.tracks.get(tid)

    def labels(self) -> dict:
        """Live view: track id -> (text, tone)."""
        out = {}
        with self.lock:
            for tid, st in self.tracks.items():
                if st.emp:
                    p = self.people(st.emp) or {}
                    name = p.get("name") or st.emp
                    text = f"{name} · {p['code']}" if p.get("code") else name
                    out[tid] = (("~" if st.via == "body" else "") + text, "green")
                elif st.person:
                    out[tid] = (st.person[:10], "amber")     # e.g. "per_3f9a1c": name it in the cloud
                elif st.unknown:
                    out[tid] = ("Unknown", "amber")
        return out

    def summary(self) -> dict:
        with self.lock:
            return {"tracks": len(self.tracks), "identified": sum(1 for s in self.tracks.values() if s.emp),
                    "unknown": sum(1 for s in self.tracks.values() if s.unknown),
                    "persons": sum(1 for s in self.tracks.values() if s.person and not s.emp), **self.stats}
