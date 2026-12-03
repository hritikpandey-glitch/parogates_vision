"""Zones, lines and schedules in the cloud's normalised frame coordinates (0..1, x right, y down)."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

Point = tuple[float, float]

LINE_CONFIRM_FRAMES = 3   # a crossing counts only after this many frames on the new side
SEGMENT_MARGIN = 0.05     # how far past the segment ends (as a share of its length) a crossing still counts


def bottom_centre(box) -> Point:
    """Feet / base of an object standing on the floor."""
    return ((box[0] + box[2]) / 2, box[3])


def centre(box) -> Point:
    """Desk and seated events use the box centre."""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def box_area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def point_in_polygon(p: Point, poly) -> bool:
    """Ray casting. `poly` None or with fewer than 3 points = the whole frame."""
    if not poly or len(poly) < 3:
        return True
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _xy(p) -> Point:
    return (p["x"], p["y"]) if isinstance(p, dict) else (p[0], p[1])


def line_side(line: dict, p: Point) -> int:
    """sign((to.x-from.x)*(P.y-from.y) - (to.y-from.y)*(P.x-from.x)): +1, -1, or 0 exactly on the line."""
    (fx, fy), (tx, ty) = _xy(line["from"]), _xy(line["to"])
    v = (tx - fx) * (p[1] - fy) - (ty - fy) * (p[0] - fx)
    return (v > 0) - (v < 0)


def along_segment(line: dict, p: Point) -> float:
    """Position of P's projection along the segment: 0 at `from`, 1 at `to`."""
    (fx, fy), (tx, ty) = _xy(line["from"]), _xy(line["to"])
    dx, dy = tx - fx, ty - fy
    l2 = dx * dx + dy * dy
    return ((p[0] - fx) * dx + (p[1] - fy) * dy) / l2 if l2 > 0 else 0.0


class LineCounter:
    """Counts tracks crossing one line. forward = negative side -> positive side. Each track counts at most
    once; a crossing is confirmed only after LINE_CONFIRM_FRAMES consecutive frames on the new side."""

    def __init__(self, line: dict, confirm_frames: int = LINE_CONFIRM_FRAMES):
        self.line = line
        self.direction = line.get("direction") or "any"
        self.confirm = confirm_frames
        self.side: dict[int, int] = {}           # track -> confirmed side
        self.pending: dict[int, tuple[int, int, bool]] = {}  # track -> (new side, frames seen, inside segment)
        self.counted: set[int] = set()

    def update(self, track_id: int, p: Point) -> int:
        """+1 forward, -1 backward when a crossing is confirmed now (and allowed by `direction`), else 0."""
        if track_id in self.counted:
            return 0
        s = line_side(self.line, p)
        if s == 0:
            return 0
        prev = self.side.get(track_id)
        if prev is None:
            self.side[track_id] = s
            return 0
        if s == prev:
            self.pending.pop(track_id, None)  # jitter back to the old side: start over
            return 0
        t = along_segment(self.line, p)
        within = -SEGMENT_MARGIN <= t <= 1 + SEGMENT_MARGIN
        new_side, n, inside = self.pending.get(track_id, (s, 0, False))
        n, inside = n + 1, inside or within
        if n < self.confirm:
            self.pending[track_id] = (new_side, n, inside)
            return 0
        self.pending.pop(track_id, None)
        self.side[track_id] = s
        if not inside:
            return 0  # walked past beside the segment, not through it
        crossing = 1 if s > 0 else -1
        if (self.direction == "forward" and crossing < 0) or (self.direction == "backward" and crossing > 0):
            return 0
        self.counted.add(track_id)
        return crossing

    def forget(self, track_id: int):
        self.side.pop(track_id, None)
        self.pending.pop(track_id, None)
        self.counted.discard(track_id)


def parse_hhmm(s: str) -> dt.time:
    h, m = s.strip().split(":")[:2]
    return dt.time(int(h) % 24, int(m))


def in_schedule(schedule: dict | None, tz: str | None, now_utc: dt.datetime | None = None) -> bool:
    """`schedule` None = always on. {from, to} in the config's timezone; from > to crosses midnight."""
    if not schedule or not schedule.get("from") or not schedule.get("to"):
        return True
    now_utc = now_utc or dt.datetime.now(dt.timezone.utc)
    try:
        local = now_utc.astimezone(ZoneInfo(tz or "UTC")).time()
    except Exception:
        local = now_utc.time()
    a, b = parse_hhmm(schedule["from"]), parse_hhmm(schedule["to"])
    if a == b:
        return True
    if a < b:
        return a <= local < b
    return local >= a or local < b


def polygon_area(poly) -> float:
    """Shoelace area of a polygon of (x, y) points."""
    pts = [_xy(p) for p in poly or []]
    if len(pts) < 3:
        return 0.0
    return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                   for i in range(len(pts)))) / 2


def box_polygon_overlap(box, poly) -> float:
    """Area of the part of `poly` inside the box (x1, y1, x2, y2): the polygon clipped by the box's four edges
    (Sutherland-Hodgman; exact for any polygon, the clip window is convex)."""
    pts = [_xy(p) for p in poly or []]
    x1, y1, x2, y2 = box
    for inside, cut in (
            (lambda p: p[0] >= x1, lambda a, b: (x1, a[1] + (b[1] - a[1]) * (x1 - a[0]) / (b[0] - a[0]))),
            (lambda p: p[0] <= x2, lambda a, b: (x2, a[1] + (b[1] - a[1]) * (x2 - a[0]) / (b[0] - a[0]))),
            (lambda p: p[1] >= y1, lambda a, b: (a[0] + (b[0] - a[0]) * (y1 - a[1]) / (b[1] - a[1]), y1)),
            (lambda p: p[1] <= y2, lambda a, b: (a[0] + (b[0] - a[0]) * (y2 - a[1]) / (b[1] - a[1]), y2))):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            if inside(b):
                if not inside(a):
                    out.append(cut(a, b))
                out.append(b)
            elif inside(a):
                out.append(cut(a, b))
        pts = out
        if not pts:
            return 0.0
    return polygon_area(pts)
