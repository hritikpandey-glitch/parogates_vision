
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Line:
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self):
        dx, dy = self.x2 - self.x1, self.y2 - self.y1
        length = math.hypot(dx, dy)
        if length < 1e-6:
            raise ValueError("counting line has zero length")
        self.length = length
        self.ux, self.uy = dx / length, dy / length           # along the line
        nx, ny = dy / length, -dx / length                     # a normal
        # Canonical orientation: normal points to +x for vertical-ish lines, +y for horizontal-ish ones.
        if (abs(nx) >= abs(ny) and nx < 0) or (abs(ny) > abs(nx) and ny < 0):
            nx, ny = -nx, -ny
        self.nx, self.ny = nx, ny

    def signed_distance(self, x: float, y: float) -> float:
        return (x - self.x1) * self.nx + (y - self.y1) * self.ny

    def along(self, x: float, y: float) -> float:
        """Position of the projection along the segment, 0..1 inside it."""
        return ((x - self.x1) * self.ux + (y - self.y1) * self.uy) / self.length


class LineCrossing:
   
    def __init__(self, line: Line, direction: str = "any", band: float = 0.01, segment_margin: float = 0.05):
        if direction not in ("any", "positive", "negative"):
            raise ValueError("direction must be any|positive|negative")
        self.line = line
        self.direction = direction
        self.band = band
        self.segment_margin = segment_margin
        self.side: dict[int, int] = {}      # track id -> last confirmed side (-1 / +1)
        self.counted: set[int] = set()

    def update(self, track_id: int, cx: float, cy: float) -> int:
        """Feed a normalised track centre. Returns +1 / -1 when the track crosses (and is counted), else 0."""
        if track_id in self.counted:
            return 0
        d = self.line.signed_distance(cx, cy)
        if abs(d) <= self.band:
            return 0
        side = 1 if d > 0 else -1
        prev = self.side.get(track_id)
        self.side[track_id] = side
        if prev is None or prev == side:
            return 0
        t = self.line.along(cx, cy)
        if t < -self.segment_margin or t > 1 + self.segment_margin:
            return 0  # passed beside the segment, not through it
        crossing = 1 if side > prev else -1
        if self.direction == "positive" and crossing < 0:
            return 0
        if self.direction == "negative" and crossing > 0:
            return 0
        self.counted.add(track_id)
        return crossing

    def forget(self, track_id: int):
        self.side.pop(track_id, None)
        self.counted.discard(track_id)
