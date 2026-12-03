"""Video sources: rtsp / file / youtube / http.

Decoding uses GStreamer with the Jetson hardware decoder (decodebin picks nvv4l2decoder, nvvidconv moves
frames out of NVMM); OpenCV's FFmpeg backend is the fallback.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import cv2
import httpx
import numpy as np

log = logging.getLogger(__name__)

RECONNECT_BACKOFF = [1, 2, 5, 10, 30]
# OpenCV finds the sink by element name (must start with "appsink"), so the appsink must not be renamed.
_GST_TAIL = "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink"


class SourceError(Exception):
    pass


@dataclass
class Frame:
    image: np.ndarray
    index: int
    time_sec: float  # video time for files, seconds since job start for live streams


def redact(url: str) -> str:
    """Hide credentials in rtsp://user:pass@host URLs before logging."""
    return re.sub(r"(//)([^/@]+)@", r"\1***@", url)


def gst_available() -> bool:
    return "GStreamer:                   YES" in cv2.getBuildInformation()


def probe(path_or_url: str) -> tuple[float, int]:
    """(fps, frame_count) via FFmpeg metadata; (0, 0) if unknown."""
    cap = cv2.VideoCapture(path_or_url, cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return (fps if 0 < fps < 240 else 0.0), max(n, 0)
    finally:
        cap.release()


# --- downloads ---------------------------------------------------------------------------------------

def download_file(url: str, dest_dir: Path, headers: dict, stop: threading.Event | None = None) -> Path:
    """Resumable HTTP download (Range requests on a .part file)."""
    name = Path(urlparse(url).path).name or "video.mp4"
    dest = dest_dir / f"{hashlib.sha1(url.encode()).hexdigest()[:12]}_{name}"
    if dest.exists():
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        h = dict(headers)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with httpx.stream("GET", url, headers=h, timeout=60, follow_redirects=True) as r:
                if r.status_code == 416:  # already complete
                    break
                if 400 <= r.status_code < 500 and r.status_code not in (408, 429):
                    raise SourceError(f"video download failed: HTTP {r.status_code} for {url}")  # retrying won't help
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_bytes(1 << 20):
                        if stop is not None and stop.is_set():
                            raise SourceError("stopped during download")
                        f.write(chunk)
            break
        except (httpx.HTTPError, OSError) as e:
            log.warning("download interrupted, resuming", extra={"url": url, "attempt": attempt, "error": str(e)})
            time.sleep(min(2 ** attempt, 30))
    else:
        raise SourceError(f"download failed: {url}")
    part.replace(dest)
    return dest


def download_youtube(url: str, dest_dir: Path) -> Path:
    """Best stream <= 720p. Video-only H.264 is preferred: no audio needed, no ffmpeg merge, hardware decode."""
    import yt_dlp

    opts = {
        "format": "bv*[height<=720][vcodec^=avc1]/b[height<=720][vcodec^=avc1]/bv*[height<=720]/b[height<=720]/b",
        "outtmpl": str(dest_dir / "yt_%(id)s_%(height)sp.%(ext)s"),
        "noplaylist": True, "quiet": True, "no_warnings": True, "continuedl": True, "retries": 10,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info))
    if not path.exists():
        raise SourceError("yt-dlp did not produce a file")
    return path


# --- readers -----------------------------------------------------------------------------------------

class VideoSource:
    def __init__(self, source: dict, settings, stop: threading.Event | None = None):
        self.type = source["type"]
        self.url = source["url"]
        self.s = settings
        self.stop_event = stop or threading.Event()
        self.is_live = self.type == "rtsp"
        self.cap: cv2.VideoCapture | None = None
        self.local_path: Path | None = None
        self.fps = 0.0
        self.total_frames = 0
        self.backend = ""
        self.index = 0
        self.t_start = time.time()
        # live grabber
        self._latest: tuple[int, np.ndarray] | None = None
        self._latest_seq = 0
        self._consumed_seq = 0
        self._cond = threading.Condition()
        self._grabber: threading.Thread | None = None
        self._grab_stop = threading.Event()

    # -- preparation (downloads) --
    def prepare(self):
        videos = self.s.path("videos")
        if self.type == "file":
            if Path(self.url).is_file():  # local path (CLI use)
                self.local_path = Path(self.url)
            else:
                url = self.url if re.match(r"^https?://", self.url) else f"{self.s.backend_base}{self.url}"
                self.local_path = download_file(url, videos, {"X-Device-Key": self.s.vision_device_key}, self.stop_event)
        elif self.type == "youtube":
            self.local_path = download_youtube(self.url, videos)
        log.info("source ready", extra={"type": self.type, "url": redact(self.url),
                                        "local": str(self.local_path) if self.local_path else None})

    # -- open / read --
    def _gst_pipeline(self) -> str:
        if self.type == "rtsp":
            return (f'rtspsrc location="{self.url}" latency=200 protocols=tcp ! application/x-rtp,media=video '
                    f'! decodebin ! {_GST_TAIL} '
                    "drop=true max-buffers=1 sync=false")
        if self.local_path:
            return f'filesrc location="{self.local_path}" ! decodebin ! {_GST_TAIL} drop=false max-buffers=4 sync=false'
        return f'souphttpsrc location="{self.url}" ! decodebin ! {_GST_TAIL} drop=false max-buffers=4 sync=false'

    def open(self):
        target = str(self.local_path) if self.local_path else self.url
        if not self.is_live:
            self.fps, self.total_frames = probe(target)
        self.cap = None
        if gst_available():
            cap = cv2.VideoCapture(self._gst_pipeline(), cv2.CAP_GSTREAMER)
            if cap.isOpened():
                self.cap, self.backend = cap, "gstreamer-nvv4l2"
        if self.cap is None:
            cap = cv2.VideoCapture(target, cv2.CAP_FFMPEG)
            if cap.isOpened():
                self.cap, self.backend = cap, "ffmpeg"
        if self.cap is None:
            raise SourceError(f"cannot open {self.type} source {redact(self.url)}")
        if self.is_live:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 0.0
            self.fps = self.fps if 0 < self.fps < 240 else 25.0
            self._grab_stop.clear()
            self._grabber = threading.Thread(target=self._grab_loop, daemon=True, name="rtsp-grabber")
            self._grabber.start()
        elif not self.fps:
            self.fps = 25.0
        log.info("source opened", extra={"backend": self.backend, "fps": self.fps, "frames": self.total_frames})

    def _grab_loop(self):
        """Live streams: always keep only the newest frame so processing never lags behind the camera."""
        while not self._grab_stop.is_set():
            ok, img = self.cap.read()
            if not ok:
                with self._cond:
                    self._latest = None
                    self._latest_seq = -1
                    self._cond.notify_all()
                return
            with self._cond:
                self._latest_seq += 1
                self._latest = (self._latest_seq, img)
                self._cond.notify_all()

    def read(self, timeout: float = 5.0) -> Frame | None:
        """Next frame, or None at end of file / when a live stream stops delivering."""
        if self.cap is None:
            return None
        if self.is_live:
            with self._cond:
                ok = self._cond.wait_for(lambda: self._latest_seq != self._consumed_seq, timeout=timeout)
                if not ok or self._latest_seq < 0 or self._latest is None:
                    return None
                seq, img = self._latest
                self._consumed_seq = seq
            self.index += 1
            return Frame(img, self.index - 1, time.time() - self.t_start)
        ok, img = self.cap.read()
        if not ok or img is None:
            return None
        self.index += 1
        return Frame(img, self.index - 1, (self.index - 1) / self.fps)

    def close(self):
        self._grab_stop.set()
        if self.cap is not None:
            self.cap.release()
        if self._grabber is not None:
            self._grabber.join(timeout=2)
        self.cap = None
