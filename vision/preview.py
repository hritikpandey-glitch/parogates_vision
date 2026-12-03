"""Annotated preview frames (MJPEG). Drawing and JPEG encoding run in their own thread; the frame loop only
drops its latest frame into a one-slot mailbox, so preview can never slow down counting."""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

GREEN, RED, AMBER, WHITE, BLACK = (60, 200, 60), (40, 40, 230), (0, 190, 255), (255, 255, 255), (0, 0, 0)


def draw(frame: np.ndarray, boxes: list[dict], line: tuple | None, counts: dict, fps: float,
         max_width: int) -> np.ndarray:
    """boxes: [{xyxy (normalised), trackId, label, state: accepted|rejected|pending}]"""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / w)
    img = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else frame.copy()
    H, W = img.shape[:2]
    if line:
        x1, y1, x2, y2 = line
        cv2.line(img, (int(x1 * W), int(y1 * H)), (int(x2 * W), int(y2 * H)), AMBER, 2, cv2.LINE_AA)
    for b in boxes:
        x1, y1, x2, y2 = (np.array(b["xyxy"]) * [W, H, W, H]).astype(int)
        color = GREEN if b["state"] == "accepted" else RED if b["state"] == "rejected" else WHITE
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        text = f"#{b['trackId']} {b['label']}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(y1 - th - 6, 0)), (x1 + tw + 4, max(y1, th + 6)), color, -1)
        cv2.putText(img, text, (x1 + 2, max(y1 - 4, th + 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLACK, 1, cv2.LINE_AA)
    by = counts.get("byProductCodes") or {}
    lines = [f"total {counts.get('total', 0)}  ok {counts.get('accepted', 0)}  rej {counts.get('rejected', 0)}  "
             f"{fps:.1f} fps"] + [f"{k}: {v}" for k, v in list(by.items())[:8]]
    pad = 18
    cv2.rectangle(img, (0, 0), (min(W, 340), pad * len(lines) + 8), BLACK, -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (6, pad * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    return img


class PreviewChannel:
    """Holds the latest annotated JPEG for one job; encodes at most `max_fps` and only while someone watches."""

    def __init__(self, max_fps: float = 10, max_width: int = 960, quality: int = 70):
        self.min_interval = 1.0 / max_fps
        self.max_width = max_width
        self.quality = quality
        self.jpeg: bytes | None = None
        self.seq = 0
        self.last_access = 0.0
        self._pending = None
        self._last_submit = 0.0
        self._cv = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="preview")
        self._thread.start()

    def wanted(self) -> bool:
        """True if a frame should be submitted now: up to max_fps while someone watched in the last 30 s,
        otherwise 1 FPS so a single preview.jpg poll still gets a recent frame."""
        now = time.time()
        interval = self.min_interval if now - self.last_access < 30 else 1.0
        return now - self._last_submit >= interval

    def submit(self, frame, boxes, line, counts, fps):
        self._last_submit = time.time()
        with self._cv:
            self._pending = (frame, boxes, line, counts, fps)  # overwrite = drop older frame
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._pending is not None or self._closed)
                if self._closed:
                    return
                item, self._pending = self._pending, None
            img = draw(*item, max_width=self.max_width)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            if ok:
                with self._cv:
                    self.jpeg = buf.tobytes()
                    self.seq += 1
                    self._cv.notify_all()

    def latest(self) -> bytes | None:
        self.last_access = time.time()
        return self.jpeg

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify_all()
