"""EVENT_HANDLERS[code] -> handler class. One handler instance per (camera, enabled event).

Handlers get every analysed frame (`frame`) and a 1 s tick (`tick`), and return Results. They never upload or
draw anything themselves: the engine turns Results into incidents (UUID, UTC time, snapshot) and spools them.
Enabled codes without a handler (or whose model is missing) are reported in /health as unsupportedEvents.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .geometry import LineCounter, _xy, bottom_centre, box_area, box_polygon_overlap, centre, polygon_area, in_schedule, point_in_polygon
from .rules import Confirm, Cooldown, HeadCount, IntervalTotal, clusters

log = logging.getLogger(__name__)

PERSON = {"person"}
VEHICLES = {"car", "truck", "bus", "motorcycle"}
# Ignore boxes smaller than this share of the frame (noise). The contract's 2% drops most people in a
# wide office view (a seated person 15 m away is ~1% of a 704x480 frame), so 0.4% is used.
MIN_BOX_AREA = 0.004


@dataclass
class Track:
    """One tracked object in the current frame. `box` is normalised [x1, y1, x2, y2]."""
    id: int
    label: str
    conf: float          # this frame's detection confidence
    box: tuple
    mean_conf: float     # running mean over the track's life
    age: int             # frames seen
    holder: int | None = None   # phones from the per-person scan: the person track holding it


@dataclass
class FrameCtx:
    camera_id: str
    now: float           # monotonic seconds
    wall: float          # time.time() of the frame
    width: int
    height: int
    tracks: list[Track]
    timezone: str | None = None
    low_light: bool = False
    faces: object | None = None   # identity.IdentityTracker of the camera (employee recognition), or None


@dataclass
class CameraState:
    """What the tick of camera-health handlers needs about the stream."""
    status: str = "offline"           # online | offline | error
    message: str | None = None
    offline_since: float | None = None   # monotonic
    ever_online: bool = False
    stats: dict | None = None         # image statistics of the latest frame (health metrics)
    stats_at: float = 0.0


@dataclass
class Result:
    code: str
    value: int | None
    confidence: float
    details: dict = field(default_factory=dict)
    wall: float | None = None         # when it happened (defaults to now)
    snapshot: bool = False            # attach the current frame with `boxes` drawn
    boxes: list = field(default_factory=list)   # [(box_norm, label)]
    zones: list = field(default_factory=list)   # polygons drawn on the snapshot too


class Handler:
    labels: set[str] = set()          # detector classes the handler needs
    small_objects = False
    use_centre = False                # desk / seated events test the box centre instead of the feet
    default_threshold: float | None = None
    models: tuple[str, ...] = ("detector",)
    frame_based = True

    def __init__(self, camera: dict, event: dict, upload: dict, timezone: str | None):
        self.camera = camera
        self.camera_id = camera["id"]
        self.code = event["code"]
        self.area_id = event.get("areaId")        # scene areas: one config entry per drawn area
        self.area_type = event.get("areaType")
        self.key = f"{self.code}#{self.area_id}" if self.area_id else self.code   # unique per camera
        self.name = event.get("name") or self.code.replace("_", " ").capitalize()
        self.kind = event.get("kind") or "alert"
        self.severity = event.get("severity") or "low"
        st = event.get("settings") or {}
        self.settings = st
        self.min_conf = float(st.get("minConfidence") or 0.0)
        self.zone = st.get("zone")
        self.line = st.get("line")
        self.schedule = st.get("schedule")
        self.timezone = timezone
        self.cooldown = Cooldown(st.get("cooldownSeconds") or 0)
        self.upload = upload
        thr = st.get("threshold")
        if thr is None and self.default_threshold is not None:
            log.info("threshold not set, using default", extra={"camera": self.camera_id, "event": self.code,
                                                                "default": self.default_threshold})
            thr = self.default_threshold
        self.threshold = thr

    def active(self, wall: float) -> bool:
        import datetime as dt
        return in_schedule(self.schedule, self.timezone, dt.datetime.fromtimestamp(wall, dt.timezone.utc))

    def point(self, t: Track):
        return centre(t.box) if self.use_centre else bottom_centre(t.box)

    def relevant(self, t: Track, ctx: FrameCtx) -> bool:
        """Right class, big enough and inside the zone (does not check confidence)."""
        if self.labels and t.label not in self.labels:
            return False
        if not self.small_objects and box_area(t.box) < MIN_BOX_AREA:
            return False
        return point_in_polygon(self.point(t), self.zone)

    def frame(self, ctx: FrameCtx) -> list[Result]:
        return []

    def tick(self, now: float, wall: float, cam: CameraState) -> list[Result]:
        return []

    def forget(self, track_id: int):
        pass

    def live_overlay(self) -> dict:
        """What live view draws for this event: zones, lines, text per track, notes at a point, HUD lines."""
        return {"zones": [self.zone] if self.zone else [], "lines": [self.line] if self.line else [],
                "track_text": {}, "notes": [], "hud": []}


# --- counting: totals per interval ---------------------------------------------------------------------
class IntervalCountHandler(Handler):
    """Items crossing the line (or entering the zone) per countIntervalSeconds; one incident per interval,
    zero intervals skipped. Without line or zone, every new track counts once."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.interval = float(self.upload.get("countIntervalSeconds") or 60)
        self.total: IntervalTotal | None = None
        self.counter = LineCounter(self.line) if self.line else None
        self.inside: dict[int, tuple[bool, int]] = {}  # zone mode: track -> (confirmed inside, frames on other side)
        self.counted: set[int] = set()
        self.n_in = self.n_out = 0     # since start, for live view

    def frame(self, ctx):
        if self.total is None:
            self.total = IntervalTotal(self.interval, ctx.now)
        for t in ctx.tracks:
            if (self.labels and t.label not in self.labels) or (not self.small_objects and box_area(t.box) < MIN_BOX_AREA):
                continue
            if t.mean_conf < self.min_conf or t.id in self.counted:
                continue
            if self.counter is not None:
                way = self.counter.update(t.id, self.point(t))
                hit = way != 0
                if way > 0:
                    self.n_in += 1
                elif way < 0:
                    self.n_out += 1
            elif self.zone:
                hit = self._entered(t)
            else:
                hit = t.age >= 3
            if hit:
                self.counted.add(t.id)
                self.total.add(t.mean_conf)
                if self.counter is None:
                    self.n_in += 1
        return []

    def live_overlay(self):
        o = super().live_overlay()
        o["hud"] = [f"{self.name}: in {self.n_in} / out {self.n_out}" if self.counter is not None
                    else f"{self.name}: {self.n_in}"]
        return o

    def _entered(self, t: Track) -> bool:
        inside_now = point_in_polygon(self.point(t), self.zone)
        state = self.inside.get(t.id)
        if state is None:
            self.inside[t.id] = (inside_now, 0)
            return False
        inside, n = state
        if inside_now == inside:
            self.inside[t.id] = (inside, 0)
            return False
        n += 1
        if n < 3:
            self.inside[t.id] = (inside, n)
            return False
        self.inside[t.id] = (inside_now, 0)
        return inside_now  # outside -> inside

    def tick(self, now, wall, cam):
        if self.total is None:
            return []
        out = self.total.flush(now)
        if out is None:
            return []
        n, conf = out
        return [Result(self.code, n, conf, {"intervalSeconds": int(self.interval)})]

    def forget(self, track_id):
        self.inside.pop(track_id, None)
        self.counted.discard(track_id)
        if self.counter:
            self.counter.forget(track_id)


def counting(labels: set[str], small: bool = False) -> type:
    return type("Count_" + "_".join(sorted(labels)), (IntervalCountHandler,), {"labels": labels, "small_objects": small})


# --- head count (level) ----------------------------------------------------------------------------------
class HeadCountHandler(Handler):
    labels = PERSON

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hc = HeadCount()

    external: tuple[int, float] | None = None   # (people Claude counted, monotonic time it stays valid until)

    def set_external(self, count: int, until: float):
        """A recent count from the Claude scene check replaces the local count until `until`."""
        self.external = (int(count), until)

    def frame(self, ctx):
        people = [t for t in ctx.tracks if self.relevant(t, ctx) and t.conf >= self.min_conf]
        conf = sum(t.conf for t in people) / len(people) if people else 1.0
        n = self.external[0] if self.external and ctx.now < self.external[1] else len(people)
        self.hc.add(ctx.now, n, conf)
        return []

    def live_overlay(self):
        o = super().live_overlay()
        o["hud"] = [f"people {self.hc.level() or 0}"]
        return o

    def tick(self, now, wall, cam):
        v = self.hc.due(now)
        return [] if v is None else [Result(self.code, v, self.hc.confidence(), {})]


# --- alerts held over time: crowd / queue / inventory ------------------------------------------------------
class HeldCountAlert(Handler):
    """Alert when the number of objects in the zone meets the condition for `hold` seconds. One alert per
    occurrence: re-armed after the condition has been false for `rearm` seconds (and the cooldown is over)."""
    hold = 60.0
    rearm = 10.0
    default_threshold = 5

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.since: float | None = None
        self.false_since: float | None = None
        self.armed = True
        self.confs: list[float] = []
        self.current = 0
        self.last_now = 0.0

    def condition(self, n: int) -> bool:
        return n >= int(self.threshold)

    def live_overlay(self):
        o = super().live_overlay()
        held = f" for {int(self.last_now - self.since)} s" if self.since is not None else ""
        o["hud"] = [f"{self.name}: {self.current}{held}"]
        return o

    def frame(self, ctx):
        objs = [t for t in ctx.tracks if self.relevant(t, ctx) and t.conf >= self.min_conf]
        self.current, self.last_now = len(objs), ctx.now
        if not self.condition(len(objs)):
            self.since = None
            self.confs = []
            self.false_since = self.false_since or ctx.now
            if not self.armed and ctx.now - self.false_since >= self.rearm:
                self.armed = True
            return []
        self.false_since = None
        self.since = self.since or ctx.now
        self.confs.append(sum(t.conf for t in objs) / len(objs) if objs else 1.0)
        self.confs = self.confs[-200:]
        if not self.armed or ctx.now - self.since < self.hold or not self.cooldown.ready("cam", ctx.now):
            return []
        self.armed = False
        self.cooldown.fire("cam", ctx.now)
        conf = round(sum(self.confs) / len(self.confs), 4)
        return [Result(self.code, len(objs), conf, {"count": len(objs), "dwellSeconds": int(ctx.now - self.since),
                                                    "trackIds": [t.id for t in objs][:50]},
                       snapshot=True, boxes=[(t.box, t.label) for t in objs])]


class QueueHandler(HeldCountAlert):
    labels = PERSON


class InventoryMismatchHandler(HeldCountAlert):
    """Objects counted in the zone differ from `threshold` for 60 s; value = counted."""
    small_objects = True
    default_threshold = None

    def relevant(self, t, ctx):
        return t.label != "person" and point_in_polygon(self.point(t), self.zone)

    def condition(self, n):
        return self.threshold is not None and n != int(self.threshold)


# --- office grouping ------------------------------------------------------------------------------------
class GroupingHandler(Handler):
    """>= threshold people whose feet are within ~2 m (0.15 of the frame width) for >= 60 s. One alert per
    group; a group that breaks up and forms again alerts again once the cooldown is over."""
    labels = PERSON
    default_threshold = 4
    radius_frac = 0.15
    hold = 60.0
    grace = 5.0   # a group survives this long without being seen (occlusion)

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.groups: list[dict] = []   # {ids, start, last, alerted, confs}

    def frame(self, ctx):
        people = [t for t in ctx.tracks if self.relevant(t, ctx) and t.conf >= self.min_conf]
        by_id = {t.id: t for t in people}
        aspect = ctx.height / ctx.width if ctx.width else 1.0
        pts = [(t.id, bottom_centre(t.box)[0], bottom_centre(t.box)[1] * aspect) for t in people]
        found = [set(g) for g in clusters(pts, self.radius_frac) if len(g) >= int(self.threshold)]
        out = []
        for ids in found:
            g = max(self.groups, key=lambda g: len(g["ids"] & ids) / len(g["ids"] | ids), default=None)
            if g is None or len(g["ids"] & ids) / len(g["ids"] | ids) < 0.5:
                g = {"ids": ids, "start": ctx.now, "last": ctx.now, "alerted": False, "confs": []}
                self.groups.append(g)
            g["ids"], g["last"] = ids, ctx.now
            g["confs"] = (g["confs"] + [sum(by_id[i].conf for i in ids) / len(ids)])[-200:]
            if not g["alerted"] and ctx.now - g["start"] >= self.hold and self.cooldown.ready("cam", ctx.now):
                g["alerted"] = True
                self.cooldown.fire("cam", ctx.now)
                boxes = [by_id[i].box for i in ids]
                union = [round(min(b[0] for b in boxes), 4), round(min(b[1] for b in boxes), 4),
                         round(max(b[2] for b in boxes), 4), round(max(b[3] for b in boxes), 4)]
                out.append(Result(self.code, len(ids), round(sum(g["confs"]) / len(g["confs"]), 4),
                                  {"durationSec": int(ctx.now - g["start"]), "trackIds": sorted(ids), "bbox": union},
                                  snapshot=True, boxes=[(by_id[i].box, "person") for i in ids]))
        self.groups = [g for g in self.groups if ctx.now - g["last"] <= self.grace]
        self.notes = []
        for g in self.groups:
            if g["last"] == ctx.now:
                xs = [by_id[i].box for i in g["ids"] if i in by_id]
                if xs:
                    self.notes.append((f"group {len(g['ids'])} · {int(ctx.now - g['start'])} s",
                                       (min(b[0] for b in xs), max(0.03, min(b[1] for b in xs) - 0.01))))
        return out

    def live_overlay(self):
        o = super().live_overlay()
        o["notes"] = list(getattr(self, "notes", []))
        return o


# --- camera health ----------------------------------------------------------------------------------------
class ImageConditionHandler(Handler):
    """Alert when an image statistic stays bad for `threshold` seconds (no snapshot); re-armed after it has
    been fine for the same time. Confidence = share of the window's samples that were bad."""
    labels: set[str] = set()
    frame_based = False
    models = ("health",)
    default_threshold = 30
    metric = ""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.bad_since: float | None = None
        self.good_since: float | None = None
        self.armed = True
        self.samples: list[bool] = []
        self.last_stats_at = 0.0

    def bad(self, stats: dict) -> bool:
        raise NotImplementedError

    def tick(self, now, wall, cam):
        if cam.status != "online" or not cam.stats or cam.stats_at == self.last_stats_at:
            return []
        self.last_stats_at = cam.stats_at
        b = self.bad(cam.stats)
        self.samples = (self.samples + [b])[-max(int(self.threshold), 5):]
        if not b:
            self.bad_since = None
            self.good_since = self.good_since or now
            if not self.armed and now - self.good_since >= float(self.threshold):
                self.armed = True
            return []
        self.good_since = None
        self.bad_since = self.bad_since or now
        if not self.armed or now - self.bad_since < float(self.threshold) or not self.cooldown.ready("cam", now):
            return []
        self.armed = False
        self.cooldown.fire("cam", now)
        conf = round(sum(self.samples) / len(self.samples), 4)
        return [Result(self.code, None, conf, {self.metric: cam.stats.get(self.metric),
                                               "durationSec": int(now - self.bad_since)})]


class BlurHandler(ImageConditionHandler):
    metric = "sharpness"   # variance of the Laplacian on a 320 px wide grey image

    def bad(self, s):
        return s["sharpness"] < 40 and s["brightness"] >= 35  # a dark image is low light, not blur


class LowLightHandler(ImageConditionHandler):
    metric = "brightness"  # mean luminance 0..255

    def bad(self, s):
        return s["brightness"] < 35


class ObstructionHandler(ImageConditionHandler):
    metric = "contrast"    # std-dev of the grey image: a covered lens is nearly uniform
    default_threshold = 10

    def bad(self, s):
        return s["contrast"] < 12


class TamperingHandler(ImageConditionHandler):
    """A sudden large change of the whole scene against the slow background model (moved / sprayed camera)."""
    metric = "sceneChange"  # mean abs difference to the slow reference, 0..255
    default_threshold = 5

    def bad(self, s):
        return s.get("sceneChange", 0) > 60


class OfflineHandler(Handler):
    """camera_offline: no frames for `threshold` seconds. One alert per outage."""
    labels: set[str] = set()
    frame_based = False
    models = ()
    default_threshold = 60

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.alerted_outage: float | None = None

    def tick(self, now, wall, cam):
        if cam.status == "online" or cam.offline_since is None:
            self.alerted_outage = None
            return []
        down = now - cam.offline_since
        if down < float(self.threshold) or self.alerted_outage == cam.offline_since:
            return []
        self.alerted_outage = cam.offline_since
        return [Result(self.code, None, 1.0, {"offlineSeconds": int(down), "status": cam.status,
                                              "message": cam.message}, wall=wall - down)]


class StreamLostHandler(OfflineHandler):
    """video_stream_lost: a stream that was delivering frames stopped (sent quickly, once per loss)."""
    default_threshold = 10

    def tick(self, now, wall, cam):
        if not cam.ever_online:
            return []
        return super().tick(now, wall, cam)



# --- office: seats, desk working time, away from desk ------------------------------------------------------
def _iso(ts: float) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(ts * 1000) % 1000:03d}Z"


class SeatModel:
    """Places where people sit, independent of track ids. One model per camera, shared by desk working time and
    away from desk (so they never disagree), updated once per frame.

    * New seat / sitting down: a person (>= minConfidence) whose box centre is in the desk zone and has stayed
      within SETTLE_FRAC of its box height for SETTLE_SEC, or who overlaps a chair (desk cameras rarely see legs).
    * Staying seated is lenient: the nearest person within NEAR_FRAC box heights keeps the seat, even half hidden
      behind a monitor (KEEP_CONF), and even with a new track id.
    * Standing up: the box top rises by STAND_RISE of the seated height *and* the box grows by STAND_GROW.
    * Left: no person at the seat for LEAVE_CONFIRM_SEC (a stretch or a short occlusion doesn't end it).
    * Empty chairs: chairs that no person overlaps (shown in live view and counted)."""
    SETTLE_SEC = 5.0
    SETTLE_FRAC = 0.35
    STAND_RISE = 0.45
    STAND_GROW = 1.3
    LEAVE_CONFIRM_SEC = 2.0
    NEAR_FRAC = 0.8
    KEEP_CONF = 0.3
    CHAIR_CONF = 0.35
    FORGET_EMPTY_SEC = 12 * 3600

    def __init__(self, zone, min_conf: float):
        self.zone, self.min_conf = zone, min_conf
        self.hist: dict[int, list] = {}      # track -> [(now, cx, cy, top, h)]
        self.seats: list[dict] = []
        self.empty_chairs: list = []         # Tracks of chairs nobody sits on
        self._n = 0
        self._last = (None, [])

    @classmethod
    def shared(cls, camera: dict, zone, min_conf: float) -> "SeatModel":
        """The camera's model (created by its first desk handler)."""
        ref = _SEAT_MODELS.get(id(camera))
        if ref is None or ref[0] is not camera:
            ref = _SEAT_MODELS[id(camera)] = (camera, cls(zone, min_conf))
        return ref[1]

    def _settled(self, tid: int, now: float) -> bool:
        h = [x for x in self.hist.get(tid, []) if now - x[0] <= self.SETTLE_SEC + 0.5]
        if not h or now - h[0][0] < self.SETTLE_SEC * 0.9:
            return False
        med_h = sorted(x[4] for x in h)[len(h) // 2]
        xs, ys = [x[1] for x in h], [x[2] for x in h]
        return max(max(xs) - min(xs), max(ys) - min(ys)) <= self.SETTLE_FRAC * med_h

    def arrived(self, tid: int, now: float) -> float:
        """When this track got to where it is now (the sitting started then, not when it was confirmed)."""
        h = self.hist.get(tid) or [(now,)]
        return min(x[0] for x in h if now - x[0] <= self.SETTLE_SEC + 0.5)

    def _dist(self, t, seat, aspect: float) -> float:
        cx, cy = centre(t.box)
        hh = max(t.box[3] - t.box[1], 1e-3)
        return ((cx - seat["x"]) ** 2 + ((cy - seat["y"]) * aspect) ** 2) ** 0.5 / max(seat["h"], hh)

    def update(self, ctx: "FrameCtx") -> list[dict]:
        """Seat events of this frame: {"type": "sat"|"left", "seat": seat, "now", "wall"}. Computed once per frame
        and returned again to the other handler of the camera."""
        if self._last[0] == ctx.now:
            return self._last[1]
        now = ctx.now
        events: list[dict] = []
        people = [t for t in ctx.tracks if t.label == "person" and t.conf >= self.KEEP_CONF
                  and point_in_polygon(centre(t.box), self.zone)]
        chairs = [t for t in ctx.tracks if t.label == "chair" and t.conf >= self.CHAIR_CONF]
        aspect = ctx.height / ctx.width if ctx.width else 1.0
        for t in people:
            cx, cy = centre(t.box)
            self.hist.setdefault(t.id, []).append((now, cx, cy, t.box[1], t.box[3] - t.box[1]))
            self.hist[t.id] = [x for x in self.hist[t.id] if now - x[0] <= 15]
        for tid in list(self.hist):
            if now - self.hist[tid][-1][0] > 15:
                del self.hist[tid]
        self.empty_chairs = [c for c in chairs if not any(_overlap(c.box, p.box) > 0.15 for p in people)]

        # 1) people at known seats (greedy, nearest first); occupied seats keep anyone close enough
        pairs = sorted(((self._dist(t, s, aspect), i, t, s) for t in people for i, s in enumerate(self.seats)),
                       key=lambda x: x[0])
        taken_p, taken_s, at_seat = set(), set(), {}
        for d, i, t, s in pairs:
            if d > self.NEAR_FRAC or t.id in taken_p or i in taken_s:
                continue
            if not s["occupied"] and not (t.conf >= self.min_conf and (self._settled(t.id, now) or self._on_chair(t, chairs))):
                continue   # a passer-by doesn't end an absence; re-sitting needs a real sitting
            taken_p.add(t.id)
            taken_s.add(i)
            at_seat[i] = t
        # 2) new seats: settled people (or on a chair) not at a known seat
        for t in people:
            if t.id in taken_p or t.conf < self.min_conf:
                continue
            if self._settled(t.id, now) or (self._on_chair(t, chairs) and len(self.hist[t.id]) > 3):
                self._n += 1
                cx, cy = centre(t.box)
                self.seats.append({"id": f"seat-{self._n}", "x": cx, "y": cy, "h": t.box[3] - t.box[1],
                                   "top": t.box[1], "occupied": False, "since": now, "last_occupied": None,
                                   "empty_since": None, "track": t.id, "conf": []})
                at_seat[len(self.seats) - 1] = t
                taken_p.add(t.id)
        # 3) occupancy
        for i, seat in enumerate(self.seats):
            t = at_seat.get(i)
            if t is not None and seat["occupied"]:
                rose = seat["top"] - t.box[1] > self.STAND_RISE * seat["h"]
                grew = (t.box[3] - t.box[1]) > self.STAND_GROW * seat["h"]
                if rose and grew:
                    t = None             # stood up at the desk
            if t is not None:
                seat["track"], seat["last_occupied"] = t.id, now
                seat["conf"] = (seat["conf"] + [t.conf])[-300:]
                if not seat["occupied"]:
                    start = self.arrived(t.id, now)
                    seat["occupied"], seat["since"], seat["empty_since"] = True, start, None
                    cx, cy = centre(t.box)  # re-centre on the person now sitting there
                    seat.update(x=cx, y=cy, h=t.box[3] - t.box[1], top=t.box[1])
                    events.append({"type": "sat", "seat": seat, "now": start, "wall": ctx.wall - (now - start)})
                else:   # slow drift of the reference (leaning, adjusting the chair)
                    seat["top"] = seat["top"] * 0.98 + t.box[1] * 0.02
                    seat["h"] = seat["h"] * 0.98 + (t.box[3] - t.box[1]) * 0.02
            elif seat["occupied"] and now - (seat["last_occupied"] or now) >= self.LEAVE_CONFIRM_SEC:
                seat["occupied"] = False
                seat["empty_since"] = seat["last_occupied"]
                events.append({"type": "left", "seat": seat, "now": seat["last_occupied"],
                               "wall": ctx.wall - (now - seat["last_occupied"])})
        # 4) duplicate seats: an empty seat whose centre is inside a person seated at another seat is the same
        #    desk seen twice (the person shifted, or their box changed shape): it is not someone "away"
        drop = set()
        for i, s in enumerate(self.seats):
            if s["occupied"]:
                continue
            for j, t in at_seat.items():
                if j != i and self.seats[j]["occupied"] and t.box[0] <= s["x"] <= t.box[2] \
                        and t.box[1] <= s["y"] <= t.box[3]:
                    drop.add(i)
                    break
        if drop:
            self.seats = [s for i, s in enumerate(self.seats) if i not in drop]
        self.seats = [s for s in self.seats if s["occupied"] or s["empty_since"] is not None and
                      now - s["empty_since"] < self.FORGET_EMPTY_SEC or s["empty_since"] is None and now - s["since"] < 30]
        self._last = (ctx.now, events)
        return events

    @staticmethod
    def _on_chair(t, chairs) -> bool:
        return any(_overlap(t.box, c.box) > 0.15 for c in chairs)


_SEAT_MODELS: dict[int, tuple[dict, SeatModel]] = {}


def _overlap(a, b) -> float:
    """Intersection over the area of `a`."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return ix * iy / area


def _clock(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


class DeskTimeHandler(Handler):
    """desk_working_time: one record per sitting session (value = seconds seated), sent when the person stands
    up / leaves, or every 15 min while they keep sitting. A sitting counts only after `threshold` seconds."""
    labels = {"person", "chair"}
    use_centre = True
    default_threshold = 60
    SPLIT_SEC = 15 * 60

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.seats = SeatModel.shared(self.camera, self.zone, self.min_conf)
        self.sessions: dict[str, dict] = {}   # seat id -> {start_wall, start_now, chunk_start_wall, chunk_start_now}

    def _record(self, seat, start_wall, end_wall, track, session_start: float | None = None) -> Result:
        confs = seat["conf"][-200:] or [0.0]
        return Result(self.code, int(round(end_wall - start_wall)), round(sum(confs) / len(confs), 4),
                      {"desk": seat["id"], "trackId": track, "start": _iso(start_wall), "end": _iso(end_wall),
                       "sessionStart": _iso(session_start or start_wall)},
                      wall=end_wall)

    def frame(self, ctx):
        out = []
        for ev in self.seats.update(ctx):
            seat = ev["seat"]
            if ev["type"] == "sat":
                self.sessions[seat["id"]] = {"start_now": ev["now"], "start_wall": ev["wall"], "chunk_wall": ev["wall"],
                                             "chunk_now": ev["now"], "confirmed": False}
            else:
                s = self.sessions.pop(seat["id"], None)
                if s and s["confirmed"]:
                    if ev["wall"] - s["chunk_wall"] >= 1.0:   # the last part can be empty: split just before they left
                        out.append(self._record(seat, s["chunk_wall"], ev["wall"], seat["track"], s["start_wall"]))
        for seat in self.seats.seats:
            s = self.sessions.get(seat["id"])
            if not s or not seat["occupied"]:
                continue
            if not s["confirmed"] and ctx.now - s["start_now"] >= float(self.threshold):
                s["confirmed"] = True   # backdated: the session started when they sat down
            if s["confirmed"] and ctx.now - s["chunk_now"] >= self.SPLIT_SEC:
                out.append(self._record(seat, s["chunk_wall"], ctx.wall, seat["track"], s["start_wall"]))
                s["chunk_wall"], s["chunk_now"] = ctx.wall, ctx.now
        return out

    def state(self, now: float) -> list[dict]:
        out = []
        for seat in self.seats.seats:
            s = self.sessions.get(seat["id"])
            out.append({"seat": seat["id"], "occupied": seat["occupied"], "trackId": seat["track"],
                        "seatedSec": int(now - s["start_now"]) if s and seat["occupied"] else 0,
                        "confirmed": bool(s and s["confirmed"]), "x": seat["x"], "y": seat["y"]})
        out.append({"emptyChairs": len(self.seats.empty_chairs)})
        return out

    def live_overlay(self):
        o = super().live_overlay()
        now = _mono()
        for c in self.seats.empty_chairs:
            o["track_text"][c.id] = ("empty", "blue")
        for seat in self.seats.seats:
            s = self.sessions.get(seat["id"])
            if s and seat["occupied"]:
                label = f"seated {_clock(now - s['start_now'])}" if s["confirmed"] else \
                    f"sitting… {int(now - s['start_now'])} s"
                o["track_text"][seat["track"]] = (label, "green")
        return o


class AwayHandler(Handler):
    """away_from_desk: someone who sat at a seat has been away longer than `threshold` seconds (default 1800).
    One alert per absence (value = seconds away, snapshot of the empty desk); the live view shows a red
    countdown at the empty seat."""
    labels = {"person", "chair"}
    use_centre = True
    default_threshold = 1800
    MIN_SEATED_SEC = 60      # only a real sitting establishes a desk to be away from

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.seats = SeatModel.shared(self.camera, self.zone, self.min_conf)
        self.sat_since: dict[str, float] = {}
        self.desks: set[str] = set()        # seats that had a real sitting
        self.alerted: dict[str, float] = {}  # seat -> empty_since it was alerted for

    chair_items: list | None = None   # set by the engine when it tracks chairs (Claude chair map)

    def frame(self, ctx):
        out = []
        events = self.seats.update(ctx)
        if self.chair_items is not None:
            return []   # the engine's chair states drive the countdown and the alert (Engine._update_chairs)
        for ev in events:
            seat = ev["seat"]
            if ev["type"] == "sat":
                self.sat_since[seat["id"]] = ev["now"]
        for seat in self.seats.seats:
            sid = seat["id"]
            if seat["occupied"] and ctx.now - self.sat_since.get(sid, ctx.now) >= self.MIN_SEATED_SEC:
                self.desks.add(sid)
            if seat["occupied"] or sid not in self.desks or seat["empty_since"] is None:
                continue
            away = ctx.now - seat["empty_since"]
            if away < float(self.threshold) or self.alerted.get(sid) == seat["empty_since"]:
                continue
            if not self.cooldown.ready(sid, ctx.now):
                continue
            self.alerted[sid] = seat["empty_since"]
            self.cooldown.fire(sid, ctx.now)
            confs = seat["conf"][-200:] or [0.0]
            h = seat["h"]
            box = (max(0, seat["x"] - h * 0.4), max(0, seat["y"] - h * 0.5), min(1, seat["x"] + h * 0.4),
                   min(1, seat["y"] + h * 0.5))
            out.append(Result(self.code, int(away), round(sum(confs) / len(confs), 4),
                              {"desk": seat["id"], "awaySeconds": int(away), "lastTrackId": seat["track"]},
                              snapshot=True, boxes=[(box, f"empty desk {seat['id']}")]))
        return out

    def state(self, now: float) -> list[dict]:
        if self.chair_items is not None:
            return list(self.chair_items)
        out = []
        for seat in self.seats.seats:
            if seat["id"] not in self.desks:
                continue
            away = 0 if seat["occupied"] or seat["empty_since"] is None else now - seat["empty_since"]
            out.append({"seat": seat["id"], "occupied": seat["occupied"], "awaySec": int(away),
                        "thresholdSec": int(self.threshold), "remainingSec": int(max(0, float(self.threshold) - away)),
                        "alerted": self.alerted.get(seat["id"]) == seat["empty_since"] and not seat["occupied"],
                        "x": seat["x"], "y": seat["y"]})
        return out

    def live_overlay(self):
        o = super().live_overlay()
        if self.chair_items is not None:
            return o   # the engine draws the chair labels
        now = _mono()
        limit = float(self.threshold)
        for seat in self.seats.seats:
            if seat["occupied"] or seat["id"] not in self.desks or seat["empty_since"] is None:
                continue
            away = now - seat["empty_since"]
            text = f"away {_clock(away)} · alerted" if self.alerted.get(seat["id"]) == seat["empty_since"] \
                else f"away {_clock(away)} · alert {_clock(max(0.0, limit - away))}"
            h = seat["h"]   # a red box where the person sat, labelled with the countdown
            box = (max(0.0, seat["x"] - h * 0.35), max(0.0, seat["y"] - h * 0.5), min(1.0, seat["x"] + h * 0.35),
                   min(1.0, seat["y"] + h * 0.5))
            o["notes"].append((text, (box[0], box[1]), "red", box))
        return o


# --- fire / smoke ---------------------------------------------------------------------------------------
FIRE_CODES = {"fire_smoke": {"fire", "smoke"}, "fire_detection": {"fire"}, "fire_detected": {"fire"},
              "fire_alarm": {"fire", "smoke"}, "smoke_detection": {"smoke"}, "smoke_detected": {"smoke"}}
FIRE_READY = {"ok": False}


def set_fire_ready(ok: bool):
    FIRE_READY["ok"] = bool(ok)


class FireHandler(Handler):
    """Fire / smoke (any size, even one small flame): the engine's fire model checks the whole frame about
    every FIRE_SCAN_EVERY s. MIN_HITS sightings within WINDOW s fire the alert at once (snapshot with the fire
    boxed). While it goes on, it is reported again every cooldown (default COOLDOWN s)."""
    labels = {"fire", "smoke"}
    fire_scan = True
    use_centre = True
    small_objects = True
    WINDOW = 3.0
    MIN_HITS = 2
    DEFAULT_CONF = 0.45
    COOLDOWN = 60.0
    END_GAP = 10.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.watch = FIRE_CODES.get(self.code, {"fire", "smoke"})
        self.conf_min = self.min_conf or self.DEFAULT_CONF
        if not self.cooldown.seconds:
            self.cooldown = Cooldown(self.COOLDOWN)
        self.hits: list[tuple[float, float, tuple, str]] = []   # (now, conf, box, label)
        self.since: float | None = None                         # when the current fire was first seen
        self.last: list = []

    def frame(self, ctx):
        seen = [t for t in ctx.tracks if t.label in self.watch and t.conf >= self.conf_min
                and point_in_polygon(centre(t.box), self.zone)]
        if seen:
            self.hits += [(ctx.now, t.conf, t.box, t.label) for t in seen]
            self.last = seen
        self.hits = [h for h in self.hits if ctx.now - h[0] <= self.WINDOW]
        if self.since is not None and (not self.hits or ctx.now - self.hits[-1][0] > self.END_GAP):
            self.since = None
        times = sorted({h[0] for h in self.hits})
        if len(times) < self.MIN_HITS or not seen:
            return []
        if self.since is None:
            self.since = times[0]
        if not self.cooldown.ready("cam", ctx.now):
            return []
        self.cooldown.fire("cam", ctx.now)
        best = max(seen, key=lambda t: t.conf)
        kinds = sorted({t.label for t in seen})
        boxes = [(t.box, f"{t.label.upper()} {t.conf:.2f}") for t in sorted(seen, key=lambda t: -t.conf)[:5]]
        return [Result(self.code, int(max(1, ctx.now - self.since)), round(float(best.conf), 4),
                       {"kind": "+".join(kinds), "detections": len(seen), "firstSeen": _iso(ctx.wall - (ctx.now - self.since))},
                       snapshot=True, boxes=boxes)]

    def state(self, now: float) -> list[dict]:
        return [{"burning": self.since is not None, "sinceSec": int(now - self.since) if self.since else 0}]

    def live_overlay(self):
        o = super().live_overlay()
        if self.since is not None:
            o["hud"] = [f"FIRE ALERT · {int(_mono() - self.since)} s"]
        return o


# --- phone use --------------------------------------------------------------------------------------------
class PhoneHandler(Handler):
    """mobile_phone_usage, triggered at once: a phone *in a person's hand or at their face* (the engine's
    zoomed per-person phone scan, checked against the person's wrists by the pose model) over at least
    CONFIRM_SEC, with at least one detection >= minConfidence, fires the alert straight away (value = seconds so far, snapshot). While the use goes on, a
    record per cooldown period carries the further seconds. The use ends after END_GAP s without a phone."""
    labels = {"person", "cell phone"}
    phone_scan = True          # ask the engine for zoomed per-person phone detection
    HIT_FLOOR = 0.30           # weaker phone detections still count as supporting evidence
    WINDOW = 3.0
    CONFIRM_SEC = 0.6          # first and last hit at least this far apart: a passing gesture never fires
    MIN_HITS = 3
    MIN_MEAN = 0.42            # mean confidence of the confirming hits
    END_GAP = 6.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hits: dict[int, list[tuple[float, float]]] = {}   # person track -> [(now, phone conf)]
        self.using: dict[int, dict] = {}
        self.boxes: dict[int, tuple] = {}
        self.phone_boxes: dict[int, tuple] = {}   # last phone box per person (drawn on the alert picture)
        self.external: list[tuple] = []           # (track id, box, confidence, how) from the Claude scene check
        self.muted: dict[int, float] = {}         # person -> ignore phone hits until (Claude said: not on a phone)
        self.ended: dict[int, float] = {}         # person -> when their last phone use ended

    def external_use(self, track_id: int, box, confidence: float, how: str):
        """Claude saw this person using a phone: starts a use at the next frame (already verified)."""
        self.external.append((track_id, box, confidence, how))

    def on_rejected(self, res: Result):
        """Claude rejected this alert: drop the use and ignore the person's phone hits for a minute."""
        pid = res.details.get("trackId")
        self.using.pop(pid, None)
        self.hits.pop(pid, None)
        self.muted[pid] = _mono() + 60

    @staticmethod
    def holder(phone, people):
        """The person holding the phone: its centre inside their (slightly enlarged) box; the smallest such box
        wins when people overlap."""
        cx, cy = centre(phone.box)
        best = None
        for p in people:
            w, h = p.box[2] - p.box[0], p.box[3] - p.box[1]
            if p.box[0] - 0.12 * w <= cx <= p.box[2] + 0.12 * w and p.box[1] - 0.08 * h <= cy <= p.box[3] + 0.05 * h:
                if best is None or w * h < (best.box[2] - best.box[0]) * (best.box[3] - best.box[1]):
                    best = p
        return best

    def frame(self, ctx):
        out = []
        people = [t for t in ctx.tracks if t.label == "person" and t.conf >= min(self.min_conf, 0.4)
                  and point_in_polygon(centre(t.box), self.zone)]
        by_id = {p.id: p for p in people}
        self.muted = {k: v for k, v in self.muted.items() if v > ctx.now}
        for pid, box, conf, how in self.external:   # confirmed by the Claude scene check
            if pid in self.using or ctx.now - self.ended.get(pid, -1e18) < max(60.0, self.cooldown.seconds):
                continue   # the use the local AI already reported (or one that just ended): not a new one
            self.boxes[pid] = box
            st = self.using[pid] = {"start_now": ctx.now, "start_wall": ctx.wall, "last_hit": ctx.now,
                                    "sent_now": ctx.now, "confs": [conf]}
            r = self._result(pid, st, ctx, 1, phase="started")
            r.details.update(verifiedBy="claude-scene-check", claudeConfidence=round(conf, 2), how=how)
            out.append(r)
        self.external = []
        for ph in (t for t in ctx.tracks if t.label == "cell phone" and t.conf >= self.HIT_FLOOR):
            p = by_id.get(ph.holder) if ph.holder is not None else self.holder(ph, people)
            if p is not None and p.id in self.muted:
                continue
            if p is not None:
                self.hits.setdefault(p.id, []).append((ctx.now, ph.conf))
                self.phone_boxes[p.id] = ph.box
        for p in people:
            self.boxes[p.id] = p.box
        for pid in list(self.hits):
            self.hits[pid] = [h for h in self.hits[pid] if ctx.now - h[0] <= self.WINDOW]
            hits = self.hits[pid]
            st = self.using.get(pid)
            if st is None:
                confs = [c for _, c in hits]
                if len(hits) >= self.MIN_HITS and hits[-1][0] - hits[0][0] >= self.CONFIRM_SEC and \
                        max(confs) >= self.min_conf and sum(confs) / len(confs) >= self.MIN_MEAN:
                    first = hits[0][0]
                    st = self.using[pid] = {"start_now": first, "start_wall": ctx.wall - (ctx.now - first),
                                            "last_hit": hits[-1][0], "sent_now": ctx.now,
                                            "confs": [c for _, c in hits]}
                    out.append(self._result(pid, st, ctx, ctx.now - first, phase="started"))
            else:
                if hits:
                    st["last_hit"] = max(st["last_hit"], hits[-1][0])
                    st["confs"] = (st["confs"] + [c for ts, c in hits if ts > st.get("seen", -1.0)])[-300:]
                    st["seen"] = hits[-1][0]
            if not hits and pid not in self.using:
                del self.hits[pid]
        for pid in list(self.using):
            st = self.using[pid]
            if ctx.now - st["last_hit"] > self.END_GAP:
                del self.using[pid]          # put the phone away: the time is already reported
                self.ended[pid] = ctx.now
                continue
            if self.cooldown.seconds > 0 and ctx.now - st["sent_now"] >= self.cooldown.seconds:
                out.append(self._result(pid, st, ctx, ctx.now - st["sent_now"], phase="ongoing"))
                st["sent_now"] = ctx.now
        return out

    def _result(self, pid, st, ctx, seconds: float, phase: str) -> Result:
        confs = st["confs"][-200:] or [self.min_conf]
        total = ctx.now - st["start_now"]
        return Result(self.code, max(1, int(round(seconds))), round(sum(confs) / len(confs), 4),
                      {"trackId": pid, "durationSec": int(round(total)), "phase": phase,
                       "start": _iso(st["start_wall"])},
                      snapshot=True, boxes=[(self.boxes.get(pid, (0, 0, 1, 1)), f"on phone {int(round(total))}s")]
                      + ([(self.phone_boxes[pid], "phone")] if pid in self.phone_boxes else []))

    def forget(self, track_id):
        if track_id not in self.using:
            self.hits.pop(track_id, None)
            self.boxes.pop(track_id, None)

    def state(self, now: float) -> list[dict]:
        out = []
        for pid in set(self.hits) | set(self.using):
            st = self.using.get(pid)
            n = len(self.hits.get(pid, []))
            if st or n:
                out.append({"trackId": pid, "onPhone": bool(st), "sec": int(now - st["start_now"]) if st else 0,
                            "evidence": f"{n} hit{'s' if n != 1 else ''}"})
        return out

    def live_overlay(self):
        o = super().live_overlay()
        for s in self.state(_mono()):
            o["track_text"][s["trackId"]] = (f"phone {s['sec']} s", "red") if s["onPhone"] else \
                (f"phone? {s['evidence']}", "amber")
        return o


def _mono() -> float:
    import time
    return time.monotonic()


# --- employee recognition ---------------------------------------------------------------------------------
class UnknownPersonHandler(Handler):
    """unknown_person_detected: a person whose face was checked clearly (identity.UNKNOWN_CHECKS times, face
    >= 80 px) and matched nobody on the face list. Once per track, with a snapshot; cooldown per camera."""
    labels = PERSON
    models = ("detector", "face")

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.done: set[int] = set()

    def frame(self, ctx):
        ft = ctx.faces
        if ft is None:
            return []
        out = []
        for t in ctx.tracks:
            if t.label != "person" or t.id in self.done or not self.relevant(t, ctx):
                continue
            st = ft.state(t.id)
            if st is None or not st.unknown or st.emp:
                continue
            self.done.add(t.id)
            if not self.cooldown.ready("cam", ctx.now):
                continue
            self.cooldown.fire("cam", ctx.now, track=t.id)
            out.append(Result(self.code, 1, round(t.mean_conf, 4), {"trackId": t.id, "faceChecks": st.checks},
                              snapshot=True, boxes=[(t.box, "Unknown")]))
        return out

    def forget(self, track_id):
        self.done.discard(track_id)


class AttendanceHandler(Handler):
    """employee_attendance: one sighting (value 1) when a face identifies an employee on this camera; the cloud
    takes first-in / last-out per day. The same employee again on this camera after REPEAT_SEC (or the
    cooldown, if longer), so their last sighting of the day stays current."""
    labels = PERSON
    models = ("detector", "face")
    REPEAT_SEC = 300

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.done: set[int] = set()
        self.last: dict[str, float] = {}
        self.repeat = max(self.REPEAT_SEC, float(self.settings.get("cooldownSeconds") or 0))

    def frame(self, ctx):
        ft = ctx.faces
        if ft is None:
            return []
        out = []
        for t in ctx.tracks:
            if t.label != "person" or t.id in self.done or not self.relevant(t, ctx):
                continue
            st = ft.state(t.id)
            if st is None or not st.emp or st.via != "face":
                continue
            self.done.add(t.id)
            if ctx.now - self.last.get(st.emp, -1e18) < self.repeat:
                continue
            self.last[st.emp] = ctx.now
            out.append(Result(self.code, 1, round(st.face_score(), 4), {"trackId": t.id}))
        return out

    def forget(self, track_id):
        self.done.discard(track_id)


# --- restricted area --------------------------------------------------------------------------------------
@dataclass
class Visit:
    """One stay of a person track inside a zone (entry confirmed until exit)."""
    track: int
    entered_now: float
    entered_wall: float
    conf: float
    box: tuple
    last_inside: float
    entry_sent: bool = False
    entry_blocked: bool = False      # re-entered within the cooldown: never an entry alert for this stay
    exit_due: bool = False           # an exit report is owed (the stay was seen while the exit event was on)
    details: dict = field(default_factory=dict)   # the entry report's details (identity added by the engine)
    key: int | None = None           # the track id following the stay now (differs from `track` after a hand-over)
    label: str = "person"
    handovers: int = 0


class ZoneVisits:
    """Who is inside a zone, without flicker. The point of a person is their feet (box bottom-centre).

    Entry: inside on ENTRY_FRAMES consecutive confident frames spanning >= ENTRY_SEC.
    Exit: outside for EXIT_SEC, or the track lost for LOST_SEC while last seen inside.
    Detections below minConfidence say nothing about the side (they only keep the track alive).
    Track hand-over: when the tracker gives a person a new id (far, half-hidden people at a door often do), a new
    track confirmed inside near a stay whose track is not seen any more takes that stay over: no new entry and
    no exit for the old id. Shared by the
    camera's entry and exit handlers on the same zone (they step it once per frame), so both see the same
    stays and an exit always pairs with its entry (same trackId / enteredAt)."""
    ENTRY_FRAMES = 3
    ENTRY_SEC = 0.5
    EXIT_SEC = 1.5
    LOST_SEC = 3.0
    HANDOVER_DIST = 0.08       # frame fractions
    HANDOVER_HEIGHTS = 1.2     # ... or this many of the lost person's box heights, if more

    def __init__(self, zone, min_conf: float, labels=PERSON, overlap: float | None = None):
        self.zone, self.min_conf = zone, min_conf
        self.labels = labels                  # None = any detected object
        self.overlap = overlap                # also inside when the box covers this share of the area
        self.zone_area = polygon_area(zone)
        self.cooldowns: dict[str, Cooldown] = {}   # event code -> its cooldown (kept with the stays)
        self.tr: dict[int, dict] = {}     # track -> {run, run_since, run_conf, out_since, last_seen}
        self.visits: dict[int, Visit] = {}
        self._ctx = None
        self.entered: list[Visit] = []    # this frame
        self.left: list[tuple[Visit, float, float]] = []   # this frame: (stay, ended now, ended wall)

    @classmethod
    def shared(cls, camera: dict, zone, min_conf: float, family: str = "", area_id=None,
               labels=PERSON, overlap: float | None = None) -> "ZoneVisits":
        """One per camera + event family + area (+ zone, confidence, classes). Keyed by the camera *id*, so a new
        config version that keeps an area's zone keeps who is inside it (prune() drops areas that went away)."""
        key = (camera["id"], family, area_id, repr(zone), round(min_conf, 4),
               None if labels is None else tuple(sorted(labels)), overlap)
        zv = _ZONE_VISITS.get(key)
        if zv is None:
            zv = _ZONE_VISITS[key] = cls(zone, min_conf, labels, overlap)
        return zv

    @staticmethod
    def prune(camera_id: str, keep):
        """After a camera's handlers were rebuilt: drop the state of areas no handler uses any more (no exit)."""
        ids = {id(z) for z in keep}
        for k in [k for k, z in _ZONE_VISITS.items() if k[0] == camera_id and id(z) not in ids]:
            del _ZONE_VISITS[k]

    def cooldown_for(self, code: str, seconds: float) -> Cooldown:
        cd = self.cooldowns.get(code)
        if cd is None:
            cd = self.cooldowns[code] = Cooldown(seconds)
        cd.seconds = float(seconds or 0)
        return cd

    def step(self, ctx: FrameCtx):
        if self._ctx is ctx:
            return
        self._ctx = ctx
        self.entered, self.left = [], []
        now = ctx.now
        for t in ctx.tracks:
            if (self.labels is not None and t.label not in self.labels) or box_area(t.box) < MIN_BOX_AREA:
                continue
            s = self.tr.setdefault(t.id, {"run": 0, "run_since": now, "run_conf": 0.0, "out_since": None,
                                          "last_seen": now})
            s["last_seen"] = now
            v = self.visits.get(t.id)
            if t.conf < self.min_conf:
                if v is None:
                    s["run"] = 0
                continue
            inside = self.inside(t.box)
            if v is None:
                if not inside:
                    s["run"] = 0
                    continue
                if s["run"] == 0:
                    s["run_since"], s["run_conf"] = now, 0.0
                s["run"] += 1
                s["run_conf"] = max(s["run_conf"], t.conf)
                if s["run"] >= self.ENTRY_FRAMES and now - s["run_since"] >= self.ENTRY_SEC - 1e-6:
                    s["out_since"] = None
                    old = self._lost_nearby(t, now)
                    if old is not None:          # the same person under a new track id: the stay goes on
                        v = self.visits[t.id] = self.visits.pop(old)
                        self.tr.pop(old, None)
                        v.key, v.last_inside, v.box, v.handovers = t.id, now, t.box, v.handovers + 1
                        continue
                    v = self.visits[t.id] = Visit(t.id, s["run_since"], ctx.wall - (now - s["run_since"]),
                                                  s["run_conf"], t.box, now, key=t.id, label=t.label)
                    self.entered.append(v)
            elif inside:
                s["out_since"] = None
                v.last_inside, v.box, v.conf = now, t.box, max(v.conf, t.conf)
            else:
                s["out_since"] = s["out_since"] if s["out_since"] is not None else now
                if now - s["out_since"] >= self.EXIT_SEC - 1e-6:
                    self._leave(t.id, s["out_since"], ctx)
        for tid in list(self.tr):
            s = self.tr[tid]
            if now - s["last_seen"] < self.LOST_SEC - 1e-6:
                continue
            if tid in self.visits:
                self._leave(tid, s["last_seen"], ctx)   # lost while inside
            self.tr.pop(tid, None)

    def inside(self, box) -> bool:
        """Feet in the area; for areas on a wall (a shrine on a shelf) also a body covering enough of it."""
        if point_in_polygon(bottom_centre(box), self.zone):
            return True
        return bool(self.overlap) and self.zone_area > 0 and \
            box_polygon_overlap(box, self.zone) >= self.overlap * self.zone_area

    def _lost_nearby(self, t: Track, now: float):
        """Key of a stay whose track was not seen this frame and whose feet were last near this track's feet."""
        fx, fy = bottom_centre(t.box)
        best, best_d = None, None
        for key, v in self.visits.items():
            so = self.tr.get(key)
            if key == t.id or so is None or so["last_seen"] >= now or v.label != t.label:
                continue
            vx, vy = bottom_centre(v.box)
            d = ((fx - vx) ** 2 + (fy - vy) ** 2) ** 0.5
            if d <= max(self.HANDOVER_DIST, self.HANDOVER_HEIGHTS * (v.box[3] - v.box[1])) and \
                    (best_d is None or d < best_d):
                best, best_d = key, d
        return best

    def _leave(self, tid: int, end_now: float, ctx: FrameCtx):
        v = self.visits.pop(tid)
        s = self.tr.get(tid)
        if s is not None:
            s["run"], s["out_since"] = 0, None
        self.left.append((v, end_now, ctx.wall - (ctx.now - end_now)))


_ZONE_VISITS: dict[tuple, ZoneVisits] = {}


# Zone families: <family>_entry / <family>_exit (or one code) run the same logic with their own zone, name, label.
ZONE_FAMILIES = {
    "restricted_area": ("restricted", "RESTRICTED AREA"),
    "temple_zone": ("temple", "TEMPLE ZONE"),
    "hazard_zone": ("hazard", "HAZARD ZONE"),
    "defect_area": ("defect area", "DEFECT AREA"),
    "wall_collision": ("wall", "WALL COLLISION"),
    "wall_breach": ("wall", "WALL BREACH"),
    "custom_area": ("area", "AREA ENTRY"),
    "storage_area_access": ("storage", "STORAGE AREA"),
    "shadow_area_presence": ("shadow", "SHADOW AREA"),
    "temple_area_crowd": ("temple", "TEMPLE CROWD"),
    "work_area_unattended": ("work area", "UNATTENDED"),
    "parking_overstay": ("parking", "OVERSTAY"),
    "doorway_blocked": ("doorway", "DOORWAY BLOCKED"),
    "assembly_point_blocked": ("assembly point", "ASSEMBLY POINT BLOCKED"),
}
# Areas usually drawn on a wall object (a temple / shrine on a shelf): the feet of someone standing at it are
# below the area (often hidden behind desks), so a person also counts as there when their box covers at least
# AREA_OVERLAP of the drawn area. Floor areas (hazard, restricted...) keep the feet rule.
AREA_OVERLAP = 0.15
OVERLAP_FAMILIES = {"temple_zone", "temple_area_crowd"}
WALL_BAND = 0.025   # a wall drawn as a line: feet within this (frame fraction) of the wall line


def line_band(line: dict, half: float = WALL_BAND) -> list:
    """A thin polygon around a drawn line segment (the strip next to a wall where feet mean contact)."""
    (fx, fy), (tx, ty) = _xy(line["from"]), _xy(line["to"])
    dx, dy = tx - fx, ty - fy
    n = (dx * dx + dy * dy) ** 0.5 or 1.0
    ux, uy = dx / n * half, dy / n * half          # along the line (extends the ends a little)
    px, py = -dy / n * half, dx / n * half         # across it
    return [[fx - ux + px, fy - uy + py], [tx + ux + px, ty + uy + py],
            [tx + ux - px, ty + uy - py], [fx - ux - px, fy - uy - py]]


def zone_family(code: str) -> str:
    for suf in ("_entry", "_exit"):
        if code.endswith(suf):
            return code[: -len(suf)]
    return code


def area_zone(h: Handler) -> list:
    """The handler's area: its zone, or the strip along its line; ValueError when neither is drawn."""
    zone = h.zone
    if (not zone or len(zone) < 3) and h.line and h.line.get("from") and h.line.get("to"):
        zone = line_band(h.line)
    if not zone or len(zone) < 3:
        what = "a zone or a line" if h.code.startswith("wall_") else "a zone"
        raise ValueError(f"{h.code}: needs {what} (draw the area on the camera)")
    return zone


def area_details(h: Handler, d: dict) -> dict:
    """areaId / areaType on every report of a scene-area event (the engine and the replay call this)."""
    if getattr(h, "area_id", None):
        d.setdefault("areaId", h.area_id)
    if getattr(h, "area_type", None):
        d.setdefault("areaType", h.area_type)
    return d


class RestrictedAreaHandler(Handler):
    """Who is inside a drawn area, per area (camera + code + areaId): restricted_area_entry / _exit and every
    ZONE_FAMILIES entry. An entry alert (snapshot with the area) once a person's feet are inside (3 frames and
    0.5 s); no alert outside the schedule (one is sent if the schedule starts while they are still inside), none
    for a person who re-enters within cooldownSeconds. Exit: value = seconds inside, sent for every stay seen
    while the exit event was on. Entry and exit of the same area share the stays, so they pair (trackId,
    enteredAt); identity is added by the engine (trackId)."""
    labels = PERSON
    visit_labels = PERSON   # what can be "inside" (None = any object)
    all_hours = True        # the engine passes frames outside the schedule too; the schedule is applied here
    phase = "entry"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.family = zone_family(self.code)
        name, self.label = ZONE_FAMILIES.get(self.family, (self.family.replace("_", " "), self.family.upper()))
        self.zone = area_zone(self)
        self.zone_name = self.settings.get("zoneName") or self.area_type or name
        # Entry and exit of the same area follow the same stays: when the camera has both, the entry's zone and
        # minConfidence decide who is inside (zones drawn separately for each never match exactly).
        entry = next((e for e in self.camera.get("events") or []
                      if e.get("code") == self.family + "_entry" and e.get("areaId") == self.area_id), None)
        est = (entry or {}).get("settings") or {}
        if self.code.endswith("_exit") and est.get("zone") and len(est["zone"]) >= 3:
            self.zone = est["zone"]
            self.min_conf = float(est.get("minConfidence") or 0.0)
        self.visits = ZoneVisits.shared(self.camera, self.zone, self.min_conf, self.family, self.area_id,
                                        self.visit_labels,
                                        AREA_OVERLAP if self.family in OVERLAP_FAMILIES else None)
        self.cooldown = self.visits.cooldown_for(self.code, self.cooldown.seconds)   # kept across config versions

    @staticmethod
    def who(ctx: FrameCtx, v: Visit) -> dict:
        """Identity of the stay (the engine's face / person-id tracker), by its current or first track id."""
        ft = ctx.faces
        if ft is None:
            return {}
        for tid in (v.key, v.track):
            ident = ft.who(tid) if tid is not None else None
            if ident:
                return ident
        return {}

    def details(self, v: Visit) -> dict:
        return area_details(self, {"trackId": v.track, "bbox": [round(float(x), 4) for x in v.box],
                                   "zone": self.zone_name, "phase": self.phase, "enteredAt": _iso(v.entered_wall)})

    def live_overlay(self):
        o = super().live_overlay()
        o["zones"] = [self.zone]
        now = _mono()
        for tid, v in self.visits.visits.items():
            o["track_text"][tid] = (f"{self.zone_name} {int(now - v.entered_now)} s", "red")
        return o


class RestrictedEntryHandler(RestrictedAreaHandler):
    def frame(self, ctx):
        self.visits.step(ctx)
        on = self.active(ctx.wall)
        out = []
        for v in list(self.visits.visits.values()):
            if v.entry_sent or v.entry_blocked or not on:
                continue
            ident = self.who(ctx, v)
            person = ident.get("employeeId") or ident.get("personId")
            keys = [("track", v.track)] + ([("person", person)] if person else [])
            if not all(self.cooldown.ready(k, ctx.now) for k in keys):
                v.entry_blocked = True    # came back within the cooldown: no second entry (the exit still comes)
                continue
            for k in keys:
                self.cooldown.fire(k, ctx.now)
            v.entry_sent = True
            r = Result(self.code, None, round(float(v.conf), 4), self.details(v), wall=v.entered_wall,
                       snapshot=True, boxes=[(v.box, f"{self.label} {v.conf:.2f}")], zones=[self.zone])
            v.details = r.details         # the engine adds who it is; the exit reuses it
            out.append(r)
        return out


class WallCollisionHandler(RestrictedEntryHandler):
    """wall_collision: a person's feet reach the wall (its drawn area, or the strip WALL_BAND either side of a
    drawn line). One alert per contact, same rules as an entry. No exit report."""
    phase = "collision"


class AreaPresenceHandler(RestrictedEntryHandler):
    """One alert per person entering the area, no exit: wall_breach, custom_area_entry, storage_area_access,
    shadow_area_presence."""
    phase = "presence"


class RestrictedExitHandler(RestrictedAreaHandler):
    phase = "exit"
    IDENTITY = ("employeeId", "employeeCode", "employeeName", "faceScore", "via", "personId")

    def frame(self, ctx):
        self.visits.step(ctx)
        if self.active(ctx.wall):
            for v in self.visits.visits.values():
                v.exit_due = True
            for v, _, _ in self.visits.left:
                v.exit_due = True
        out = []
        for v, end_now, end_wall in self.visits.left:
            if not v.exit_due:
                continue
            dwell = int(round(max(0.0, end_now - v.entered_now)))
            d = {**self.details(v), "dwellSeconds": dwell}
            d.update({k: v.details[k] for k in self.IDENTITY if v.details.get(k) is not None})
            if not d.get("employeeId"):
                ident = self.who(ctx, v)
                d.update({k: ident[k] for k in self.IDENTITY if ident.get(k) is not None})
                if d.get("employeeId"):
                    d.pop("personId", None)
            out.append(Result(self.code, dwell, round(float(v.conf), 4), d, wall=end_wall,
                              snapshot=True, boxes=[(v.box, f"left after {dwell}s")], zones=[self.zone]))
        return out


class AreaDwellHandler(RestrictedAreaHandler):
    """Something stays in the area for `threshold` seconds: one alert per stay (value = seconds so far), then
    none until it has left. parking_overstay (vehicles, default 1 h), doorway_blocked / assembly_point_blocked
    (any object or person standing still in it, default 2 min)."""
    phase = "dwell"
    default_threshold = 120

    def frame(self, ctx):
        self.visits.step(ctx)
        if not self.active(ctx.wall):
            return []
        limit = float(self.threshold or self.default_threshold)
        out = []
        for v in list(self.visits.visits.values()):
            secs = ctx.now - v.entered_now
            if v.entry_sent or secs < limit or not self.cooldown.ready(v.track, ctx.now):
                continue
            self.cooldown.fire(v.track, ctx.now)
            v.entry_sent = True
            d = {**self.details(v), "dwellSeconds": int(secs), "object": v.label, "limitSeconds": int(limit)}
            out.append(Result(self.code, int(secs), round(float(v.conf), 4), d, snapshot=True,
                              boxes=[(v.box, f"{self.label} {int(secs)}s")], zones=[self.zone]))
        return out


class ParkingOverstayHandler(AreaDwellHandler):
    labels = VEHICLES
    visit_labels = VEHICLES
    default_threshold = 3600


class AreaBlockedHandler(AreaDwellHandler):
    labels: set[str] = set()     # any class
    visit_labels = None
    default_threshold = 120


class AreaCountHandler(HeldCountAlert):
    """Held people counts in a scene area (temple_area_crowd: >= threshold people, default 5, for `hold` s;
    work_area_unattended: nobody for `threshold` s, default 300)."""
    labels = PERSON
    hold = 10.0

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.zone = area_zone(self)
        self.zone_area = polygon_area(self.zone)

    def relevant(self, t, ctx) -> bool:
        if super().relevant(t, ctx):
            return True
        return zone_family(self.code) in OVERLAP_FAMILIES and t.label in self.labels and self.zone_area > 0 and \
            box_polygon_overlap(t.box, self.zone) >= AREA_OVERLAP * self.zone_area


class AreaCrowdHandler(AreaCountHandler):
    default_threshold = 5


class AreaUnattendedHandler(AreaCountHandler):
    use_centre = True            # people at a workstation are often seated: their feet are hidden
    default_threshold = 300

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hold = float(self.threshold or self.default_threshold)

    def condition(self, n: int) -> bool:
        return n == 0

    def frame(self, ctx):
        out = super().frame(ctx)
        for r in out:
            r.value = r.details.get("dwellSeconds")
            r.details["phase"] = "unattended"
        return out


FACE_CODES = {"employee_attendance", "unknown_person_detected"}
FACE_READY = {"ok": False}   # set by the engine once the face models are loaded


def set_face_ready(ok: bool):
    FACE_READY["ok"] = bool(ok)

# --- registry ---------------------------------------------------------------------------------------------
EVENT_HANDLERS: dict[str, type[Handler]] = {
    # totals per interval (§5.2.1)
    "person_counting": counting(PERSON),
    "visitor_counting": counting(PERSON),
    "passenger_counting": counting(PERSON),
    "people_flow_analysis": counting(PERSON),
    "vehicle_entry": counting(VEHICLES),
    "vehicle_exit": counting(VEHICLES),
    "traffic_vehicle_count": counting(VEHICLES),
    "school_bus_count": counting({"bus"}),
    "bottle_counting": counting({"bottle"}, small=True),
    "object_counted": type("Count_objects", (IntervalCountHandler,), {"labels": set(), "small_objects": True}),
    # level
    "head_count": HeadCountHandler,
    # held counts
    "queue_too_long": QueueHandler,
    "inventory_mismatch": InventoryMismatchHandler,
    # office
    "office_grouping": GroupingHandler,
    "desk_working_time": DeskTimeHandler,
    "away_from_desk": AwayHandler,
    "mobile_phone_usage": PhoneHandler,
    "employee_attendance": AttendanceHandler,
    # safety
    **{c: FireHandler for c in FIRE_CODES},
    "unknown_person_detected": UnknownPersonHandler,
    # scene areas (one config entry per drawn area: state per camera + code + areaId)
    **{f"{f}_entry": RestrictedEntryHandler for f in ("restricted_area", "temple_zone", "hazard_zone", "defect_area")},
    **{f"{f}_exit": RestrictedExitHandler for f in ("restricted_area", "temple_zone", "hazard_zone", "defect_area")},
    "wall_collision": WallCollisionHandler,
    "wall_breach": AreaPresenceHandler,
    "custom_area_entry": AreaPresenceHandler,
    "storage_area_access": AreaPresenceHandler,
    "shadow_area_presence": AreaPresenceHandler,
    "temple_area_crowd": AreaCrowdHandler,
    "work_area_unattended": AreaUnattendedHandler,
    "parking_overstay": ParkingOverstayHandler,
    "doorway_blocked": AreaBlockedHandler,
    "assembly_point_blocked": AreaBlockedHandler,
    # camera health
    "camera_offline": OfflineHandler,
    "video_stream_lost": StreamLostHandler,
    "camera_blurred": BlurHandler,
    "low_light": LowLightHandler,
    "camera_obstruction": ObstructionHandler,
    "camera_tampering": TamperingHandler,
}

# Known codes this device can't run yet: the model they need (heartbeat reports it as stopped) and why.
MODEL_OF: dict[str, str] = {
    **{c: "pose" for c in ("table_occupancy", "guest_waiting_unattended", "fall_detection", "person_fallen",
                           "slip_and_fall")},
    **{c: "face" for c in ("employee_attendance", "unknown_person_detected")},
    **{c: "fire" for c in FIRE_CODES},
    "defect_area_change": "change",
    **{c: "ppe" for c in ("hairnet_missing", "gloves_missing", "apron_missing", "face_mask_missing")},
    **{c: "custom" for c in ("box_counting", "pallet_counting", "package_counting", "production_count",
                             "uncovered_food", "kitchen_floor_spill", "rodent_detected", "cash_drawer_open")},
}
NEEDS = {
    "pose": "needs the pose model (not installed yet)",
    "face": "needs the face models (scripts/build_face_models.py has not been run on this device)",
    "ppe": "needs a PPE detector (no model on this device)",
    "fire": "needs a fire/smoke model (no model on this device)",
    "vehicle": "needs a licence-plate / vehicle-type model (no model on this device)",
    "action": "needs an action model (no model on this device)",
    "custom": "needs a custom-trained detector for this object (COCO has no such class)",
    "change": "needs an area change-detection model (not on this device yet)",
}
DEVICE_EVENTS = {"high_cpu_usage", "high_gpu_usage", "device_overheating", "low_storage", "processing_delay",
                 "ai_model_failure", "network_disconnected", "database_failure"}


def unsupported_reason(code: str) -> str | None:
    if code in FACE_CODES and not FACE_READY["ok"]:
        return NEEDS["face"]
    if code in FIRE_CODES and not FIRE_READY["ok"]:
        return NEEDS["fire"]
    if code in EVENT_HANDLERS:
        return None
    return NEEDS.get(MODEL_OF.get(code, ""), "no handler for this event on this device yet")


def model_for(code: str) -> str | None:
    """Model key a code needs ("custom" is not a heartbeat model key), or None."""
    return MODEL_OF.get(code)


def labels_needed(handlers) -> set[str]:
    out: set[str] = set()
    for h in handlers:
        if h.frame_based:
            if not h.labels:
                return set()  # an "any object" handler needs every class
            out |= h.labels
    return out
