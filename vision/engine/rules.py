"""Building blocks shared by the event handlers: N-of-M confirmation, cooldowns, interval totals, head count."""
from __future__ import annotations

import statistics
from collections import deque


class Confirm:
    """A condition is confirmed when it holds on >= n of the last m frames AND has kept that up for >= min_sec.
    Frames below minConfidence are pushed as False. `confidence()` = mean confidence of the confirming frames."""

    def __init__(self, n: int = 4, m: int = 6, min_sec: float = 1.0):
        self.n, self.m, self.min_sec = n, m, min_sec
        self.win: dict = {}
        self.since: dict = {}

    def push(self, key, ok: bool, conf: float, now: float) -> bool:
        w = self.win.setdefault(key, deque(maxlen=self.m))
        w.append((ok, conf))
        if sum(1 for o, _ in w if o) >= self.n:
            self.since.setdefault(key, now)
            return now - self.since[key] >= self.min_sec
        self.since.pop(key, None)
        return False

    def confidence(self, key) -> float:
        confs = [c for o, c in self.win.get(key, ()) if o]
        return round(sum(confs) / len(confs), 4) if confs else 0.0

    def forget(self, key):
        self.win.pop(key, None)
        self.since.pop(key, None)


class Cooldown:
    """No repeat for the same key within `seconds` (0 = no cooldown). Track-based events also use `once`:
    never the same event for the same track id again."""

    def __init__(self, seconds: float):
        self.seconds = float(seconds or 0)
        self.last: dict = {}
        self.fired_tracks: set = set()

    def ready(self, key, now: float) -> bool:
        return self.seconds <= 0 or now - self.last.get(key, -1e18) >= self.seconds

    def fire(self, key, now: float, track=None):
        self.last[key] = now
        if track is not None:
            self.fired_tracks.add(track)

    def track_done(self, track) -> bool:
        return track in self.fired_tracks


class IntervalTotal:
    """Items counted per `interval` seconds; flush() returns (value, mean confidence) once the interval is over,
    None when it isn't over yet or nothing was counted (zero intervals are skipped)."""

    def __init__(self, interval: float, now: float):
        self.interval = interval
        self.start = now
        self.n = 0
        self.conf_sum = 0.0

    def add(self, conf: float, n: int = 1):
        self.n += n
        self.conf_sum += conf * n

    def flush(self, now: float):
        if now - self.start < self.interval:
            return None
        n, conf = self.n, (self.conf_sum / self.n if self.n else 0.0)
        self.start, self.n, self.conf_sum = now, 0, 0.0
        return (n, round(conf, 4)) if n > 0 else None


class HeadCount:
    """Level reading: median of the last ~10 s of per-frame counts. Sends every `every` s and on a change of
    >= `jump`; while the area stays empty, the zero is repeated only hourly."""

    def __init__(self, window_sec: float = 10.0, every: float = 300.0, jump: int = 3, zero_every: float = 3600.0):
        self.window, self.every, self.jump, self.zero_every = window_sec, every, jump, zero_every
        self.samples: deque[tuple[float, int, float]] = deque()
        self.last_sent: int | None = None
        self.last_sent_at = -1e18

    def add(self, now: float, count: int, conf: float):
        self.samples.append((now, count, conf))
        while self.samples and now - self.samples[0][0] > self.window:
            self.samples.popleft()

    def level(self) -> int | None:
        if not self.samples:
            return None
        return int(round(statistics.median(c for _, c, _ in self.samples)))

    def confidence(self) -> float:
        confs = [c for _, n, c in self.samples if n > 0]
        return round(sum(confs) / len(confs), 4) if confs else 1.0

    def due(self, now: float) -> int | None:
        v = self.level()
        if v is None:
            return None
        since = now - self.last_sent_at
        if self.last_sent is None:
            send = True
        elif v == 0:  # empty: the drop to zero follows the normal rules, repeated zeros only hourly
            send = (self.last_sent != 0 and (since >= self.every or self.last_sent >= self.jump)) \
                or since >= self.zero_every
        else:
            send = since >= self.every or abs(v - self.last_sent) >= self.jump
        if not send:
            return None
        self.last_sent, self.last_sent_at = v, now
        return v


def clusters(points: list[tuple[int, float, float]], radius: float) -> list[list[int]]:
    """Single-linkage groups of (id, x, y) points closer than `radius`. Returns lists of ids."""
    ids = [p[0] for p in points]
    parent = {i: i for i in ids}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    r2 = radius * radius
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            dx, dy = points[a][1] - points[b][1], points[a][2] - points[b][2]
            if dx * dx + dy * dy <= r2:
                parent[find(points[a][0])] = find(points[b][0])
    groups: dict[int, list[int]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())
