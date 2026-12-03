"""Live-view drawing: boxes, labels, zones, lines, per-track state, alert border and the HUD.

Always drawn on a resized copy of the frame the AI ran on (never on the frame the AI reads). Coordinates are
the engine's normalised boxes, so drawing happens after the resize to the stream width and stays cheap.
Style: thin (1 px) anti-aliased boxes with rounded corners and small rounded labels, so the video stays visible.
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import cv2
import numpy as np

# BGR of the portal's colours
GREEN = (94, 197, 34)      # #22c55e person
BLUE = (246, 130, 59)      # #3b82f6 vehicle
RED = (68, 68, 239)        # #ef4444 alert / missing PPE
AMBER = (11, 158, 245)     # #f59e0b other
WHITE = (255, 255, 255)
DARK = (40, 40, 40)
TONES = {"red": RED, "green": (60, 140, 25), "amber": (0, 110, 200), "blue": (200, 120, 30)}
VEHICLE_LABELS = {"car", "truck", "bus", "motorcycle", "bicycle"}
HELPER_LABELS = {"chair", "phone on desk"}
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.33          # ~8 px text on the 960 px live frame: small labels that don't cover the scene
BIG_SCALE = 0.38           # red notes (away countdown, phone): only slightly larger, never bold
BOX_THICKNESS = 1
ALERT_SHOW_SEC = 3.0


def colour(label: str, alert: bool = False):
    if alert or label in ("fire", "smoke"):
        return RED
    if label == "person":
        return GREEN
    if label in VEHICLE_LABELS:
        return BLUE
    return AMBER


def rounded_rect(img, p1, p2, colour, thickness: int = 1, radius: int | None = None):
    """Anti-aliased rectangle with rounded corners; thickness -1 fills it. The radius follows the box size
    (small boxes get small corners) unless given."""
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    r = radius if radius is not None else int(min(10, (x2 - x1) / 6, (y2 - y1) / 6))
    r = max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), colour, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), colour, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, colour, -1, cv2.LINE_AA)
        return
    lt = cv2.LINE_AA
    cv2.line(img, (x1 + r, y1), (x2 - r, y1), colour, thickness, lt)
    cv2.line(img, (x1 + r, y2), (x2 - r, y2), colour, thickness, lt)
    cv2.line(img, (x1, y1 + r), (x1, y2 - r), colour, thickness, lt)
    cv2.line(img, (x2, y1 + r), (x2, y2 - r), colour, thickness, lt)
    if r > 0:
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, colour, thickness, lt)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, colour, thickness, lt)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, colour, thickness, lt)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, colour, thickness, lt)


def _k(img) -> float:
    """Sizes are designed for a 960 px wide live frame; larger frames (high-quality live view) scale up, so the
    labels look the same size on screen."""
    return max(1.0, img.shape[1] / 960.0)


def _label(img, text: str, x: int, y: int, bg, fg=WHITE, big: bool = False):
    """Text on a small rounded pill whose bottom-left corner is at (x, y)."""
    k = _k(img)
    scale = (BIG_SCALE if big else FONT_SCALE) * k
    thick = max(1, int(round(k * 0.75)))
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thick)
    pad = int(3 * k)
    hgt = th + base + pad
    y = max(hgt, y)
    x = min(max(0, x), max(0, img.shape[1] - tw - 2 * pad))
    rounded_rect(img, (x, y - hgt), (x + tw + 2 * pad, y), bg, -1, radius=hgt // 2)
    cv2.putText(img, text, (x + pad, y - base - int(k)), FONT, scale, fg, thick, cv2.LINE_AA)


def _pts(poly, w: int, h: int) -> np.ndarray:
    return np.array([[int(p[0] * w), int(p[1] * h)] for p in poly], np.int32)


def _xy(p):
    return (p["x"], p["y"]) if isinstance(p, dict) else (p[0], p[1])


def draw_zones(img, zones: list, lines: list):
    h, w = img.shape[:2]
    if zones:
        polys = [_pts(z, w, h) for z in zones if z and len(z) >= 3]
        if polys:   # outline only: a tinted fill costs ~10 ms per full-HD frame and colours the whole picture
            cv2.polylines(img, polys, True, AMBER, max(1, int(w / 960)), cv2.LINE_AA)
    for line in lines:
        (fx, fy), (tx, ty) = _xy(line["from"]), _xy(line["to"])
        a, b = (int(fx * w), int(fy * h)), (int(tx * w), int(ty * h))
        cv2.line(img, a, b, AMBER, 1, cv2.LINE_AA)
        # arrow along the positive side's normal: forward = negative -> positive side
        nx, ny = -(ty - fy) * h, (tx - fx) * w
        n = max((nx * nx + ny * ny) ** 0.5, 1e-6)
        mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
        L = 28
        tip = (int(mx + nx / n * L), int(my + ny / n * L))
        back = (int(mx - nx / n * L), int(my - ny / n * L))
        direction = line.get("direction") or "any"
        if direction in ("forward", "any"):
            cv2.arrowedLine(img, (mx, my), tip, AMBER, 1, cv2.LINE_AA, tipLength=0.35)
        if direction in ("backward", "any"):
            cv2.arrowedLine(img, (mx, my), back, AMBER, 1, cv2.LINE_AA, tipLength=0.35)


def draw_live(img: np.ndarray, tracks: list, *, zones=(), lines=(), track_text: dict | None = None,
              notes: list | None = None, alert: str | None = None, hud: tuple = (),
              names: dict | None = None) -> np.ndarray:
    """`img` is already the resized copy and is drawn on in place. `tracks` carry normalised boxes. `names`:
    track id -> (text, tone) of recognised employees ("Thandi Mokoena · EMP-104", green) or "Unknown" (amber)."""
    h, w = img.shape[:2]
    k = _k(img)
    bt = max(1, int(k * BOX_THICKNESS))
    draw_zones(img, list(zones), list(lines))
    track_text = track_text or {}
    names = names or {}
    for t in tracks:
        x1, y1, x2, y2 = int(t.box[0] * w), int(t.box[1] * h), int(t.box[2] * w), int(t.box[3] * h)
        if t.label in HELPER_LABELS:   # chairs / desk phones: faint outline; labelled only when it matters
            note = track_text.get(t.id) if t.id > 0 else None
            tone = note[1] if isinstance(note, tuple) else None
            if not note:
                continue   # nothing to say about it: no box (an unlabelled grey outline only adds clutter)
            c = TONES.get(tone, (150, 150, 150))
            rounded_rect(img, (x1, y1), (x2, y2), c, bt)
            _label(img, note[0] if isinstance(note, tuple) else note, x1, y1 - 2, c, big=tone == "red")
            continue
        extra = track_text.get(t.id)
        text, tone = (extra, None) if isinstance(extra, str) else (extra or (None, None))
        c = colour(t.label, alert=tone == "red")
        rounded_rect(img, (x1, y1), (x2, y2), c, bt)
        who = names.get(t.id) if t.label == "person" else None
        if who:     # recognised employee ("Name · EMP-104") or "Unknown"
            _label(img, who[0], x1, y1 - 1, TONES.get(who[1], c))
        elif t.label != "person":
            _label(img, t.label, x1, y1 - 1, RED if t.label == "cell phone" else c)
        elif t.id > 0:
            _label(img, f"#{t.id}", x1, y1 - 1, c)
        if text:   # live state, e.g. "seated 1:12:40" or "phone 45 s" (red): inside the box, at its bottom
            _label(img, text, x1 + int(2 * k), max(y1 + int(24 * k), y2 - int(2 * k)), TONES.get(tone, DARK),
                   big=tone == "red")
    for note in notes or []:   # e.g. "group 5" or a red "AWAY 12:04 · alert in 17:56" at an empty seat
        text, (x, y), *rest = note
        tone = rest[0] if rest else None
        c = TONES.get(tone, DARK)
        if len(rest) > 1 and rest[1]:   # the note belongs to an area (e.g. an empty seat): outline it, label on top
            b = rest[1]
            bx1, by1 = int(b[0] * w), int(b[1] * h)
            rounded_rect(img, (bx1, by1), (int(b[2] * w), int(b[3] * h)), c, bt)
            _label(img, text, bx1, by1 - 2, c, big=tone == "red")
            continue
        _label(img, text, int(x * w), int(y * h), c, big=tone == "red")
    if alert:
        rounded_rect(img, (1, 1), (w - 2, h - 2), RED, int(2 * k), radius=int(10 * k))
        (tw, th), _ = cv2.getTextSize(alert, FONT, 0.4 * k, max(1, int(k * 0.75)))
        rounded_rect(img, ((w - tw) // 2 - int(7 * k), int(5 * k)), ((w + tw) // 2 + int(7 * k), int(21 * k)), RED, -1,
                     radius=int(8 * k))
        cv2.putText(img, alert, ((w - tw) // 2, int(17 * k)), FONT, 0.4 * k, WHITE, max(1, int(k * 0.75)), cv2.LINE_AA)
    y = int(14 * k)
    for line in hud:
        _label(img, line, int(4 * k), y, (25, 25, 25))
        y += int(13 * k)
    return img


def clock(tz: str | None, ts: float) -> str:
    try:
        zone = ZoneInfo(tz) if tz else None
    except Exception:
        zone = None
    return dt.datetime.fromtimestamp(ts, zone).strftime("%H:%M:%S")
