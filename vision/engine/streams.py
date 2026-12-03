"""One decoder thread per camera, keeping only the newest frame.

Decoding goes through the GStreamer Python bindings with the Jetson hardware decoder (nvv4l2decoder); the pip
OpenCV has no GStreamer. H.264 is tried first, then H.265; if neither pipeline starts, this camera falls back
to FFmpeg software decoding. Hikvision / Dahua main-stream URLs are swapped for their substream for analysis
when the substream works. `file://` URLs (and plain paths) are looped in real time, for testing.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

RECONNECT_BACKOFF = (1, 2, 5, 10, 30)
FIRST_FRAME_TIMEOUT = 12.0
STALL_TIMEOUT = 10.0
_GST = None


def gst():
    global _GST
    if _GST is None:
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        _GST = Gst
    return _GST


def mask_url(url: str) -> str:
    """rtsp://user:pass@host/... -> rtsp://user:••••@host/...  (never log camera passwords)."""
    return re.sub(r"//([^:/@\s]+):[^@/\s]*@", r"//\1:••••@", url)


def substream_url(url: str) -> str | None:
    """Analysis substream for common NVR URL schemes, or None."""
    m = re.search(r"(/Streaming/Channels/\d*?)01(\b|$)", url, re.I)
    if m:
        return url[:m.start()] + m.group(1) + "02" + url[m.end():]
    if re.search(r"subtype=0\b", url):
        return re.sub(r"subtype=0\b", "subtype=1", url)
    return None


def main_stream_url(url: str) -> str | None:
    """The full-resolution main stream for a substream URL (Hikvision ...02, Dahua-style subtype=1), or None."""
    m = re.search(r"(/Streaming/Channels/\d*?)0[2-9](\b|$)", url, re.I)
    if m:
        return url[:m.start()] + m.group(1) + "01" + url[m.end():]
    if re.search(r"subtype=[1-9]\b", url):
        return re.sub(r"subtype=[1-9]\b", "subtype=0", url)
    return None


def describe_error(text: str, debug: str = "") -> tuple[str, str]:
    """(status, short human message) from a GStreamer / FFmpeg error; `debug` only helps to classify it."""
    t = f"{text} {debug}".lower()
    if "unauthorized" in t or "401" in t or "authentication" in t:
        return "error", "RTSP 401: wrong camera password"
    if "404" in t or ("not found" in t and "rtsp" in t):
        return "error", "RTSP 404: stream path not found on the camera"
    if "could not resolve" in t or "name or service not known" in t:
        return "error", "Camera host name could not be resolved"
    if "no such file" in t:
        return "error", "Video file not found"
    if "refused" in t:
        return "offline", "Connection refused by the camera"
    if "timeout" in t or "timed out" in t:
        return "offline", "Camera not reachable (timeout)"
    if "could not open resource" in t or "could not connect" in t:
        return "offline", "Camera not reachable"
    first = text.strip().splitlines()[0] if text.strip() else ""
    return "offline", first[:160] or "Stream stopped"


def _local_path(url: str) -> str | None:
    if url.startswith("file://"):
        return url[7:]
    return url if url.startswith("/") else None


def gst_pipelines(url: str) -> list[tuple[str, str]]:
    """Low-latency pipelines: no jitter buffer, newest frame only, hardware decode at full clocks."""
    sink = "appsink name=sink max-buffers=1 drop=true"
    dec = "nvv4l2decoder enable-max-performance=1"
    conv = "nvvidconv ! video/x-raw,format=BGRx"
    path = _local_path(url)
    if path is not None:   # test files play in real time
        src = f'filesrc location="{path}" ! qtdemux'
        return [("gst-nvv4l2-h264", f"{src} ! h264parse ! {dec} ! {conv} ! {sink} sync=true"),
                ("gst-nvv4l2-h265", f"{src} ! h265parse ! {dec} ! {conv} ! {sink} sync=true")]
    if url.lower().startswith(("rtsp://", "rtsps://")):
        # rtsps = RTSP over TLS with self-signed certificates: keep the scheme, skip certificate checks
        tls = " tls-validation-flags=0" if url.lower().startswith("rtsps://") else ""
        src = f'rtspsrc location="{url}" protocols=tcp latency=0 drop-on-latency=true{tls}'
        live = f"{dec} disable-dpb=true ! {conv} ! {sink} sync=false"
        return [("gst-nvv4l2-h264", f"{src} ! rtph264depay ! h264parse ! {live}"),
                ("gst-nvv4l2-h265", f"{src} ! rtph265depay ! h265parse ! {live}")]
    return []


class CameraStream:
    def __init__(self, camera_id: str, url: str, use_substream: bool = True, on_frame=None, prefer_main: bool = False):
        self.camera_id = camera_id
        self.prefer_main = prefer_main    # analyse the main stream even when the portal gave a substream URL
        self.on_frame = on_frame          # called after every new frame (wakes the engine at once)
        self.decode_ms = 0.0              # buffer map + BGRx->BGR copy of the newest frame
        self.url = url
        self.use_substream = use_substream
        self.status = "offline"
        self.message: str | None = "Connecting"
        self.backend = ""
        self.active_url = url
        self.width = self.height = 0
        self.offline_since: float | None = time.monotonic()
        self.ever_online = False
        self.connected_count = 0          # increments on every (re)connect: previews are sent on connect
        self._frame: np.ndarray | None = None
        self.seq = 0
        self.frame_at = 0.0               # monotonic time of the newest frame
        self.frame_wall = 0.0
        self.frames_in = 0
        self._fps_t, self._fps_n, self.decode_fps = time.monotonic(), 0, 0.0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self._pipeline = None
        self._t = threading.Thread(target=self._run, daemon=True, name=f"cam-{camera_id[-8:]}")

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self.stop_event.set()
        p = self._pipeline
        if p is not None:
            try:
                p.set_state(gst().State.NULL)
            except Exception:
                pass
        self._t.join(timeout=5)

    def latest(self) -> tuple[int, np.ndarray | None, float, float]:
        """(seq, frame, monotonic arrival, t0 = wall-clock capture time right after decode)."""
        with self.lock:
            return self.seq, self._frame, self.frame_at, self.frame_wall

    # --- internals ------------------------------------------------------------------------------------
    def _set(self, status: str, message: str | None):
        if status != self.status or message != self.message:
            log.info("camera status", extra={"camera": self.camera_id, "status": status, "detail": message,
                                             "backend": self.backend})
        if status == "online":
            self.offline_since = None
            if self.status != "online":
                self.connected_count += 1
            self.ever_online = True
        elif self.offline_since is None:
            self.offline_since = time.monotonic()
        self.status, self.message = status, message

    def _push(self, img: np.ndarray):
        now = time.monotonic()
        with self.lock:
            self._frame = img
            self.seq += 1
            self.frame_at, self.frame_wall = now, time.time()
        self.frames_in += 1
        self._fps_n += 1
        if now - self._fps_t >= 2.0:
            self.decode_fps = round(self._fps_n / (now - self._fps_t), 1)
            self._fps_t, self._fps_n = now, 0
        if self.status != "online":
            self._set("online", None)
        if self.on_frame is not None:
            self.on_frame()

    def _run(self):
        attempt = 0
        while not self.stop_event.is_set():
            urls = []
            sub = substream_url(self.url) if self.use_substream and not self.prefer_main else None
            main = main_stream_url(self.url) if self.prefer_main else None
            for u in (main, sub):
                if u:
                    urls.append(u)
            urls.append(self.url)
            ok = False
            last_err: tuple[str, str] | None = None   # the first specific reason wins
            for u in urls:
                for name, desc in gst_pipelines(u):
                    self.backend, self.active_url = name, u
                    res = self._run_gst(desc)
                    if res is None:   # delivered frames, then stopped (or we were asked to stop)
                        ok = True
                        break
                    if last_err is None or (res[0] == "error" and last_err[0] != "error"):
                        last_err = res
                    if res[0] == "error" and "401" in res[1]:
                        break  # a wrong password won't work with another codec either
                if ok or self.stop_event.is_set():
                    break
            if not ok and not self.stop_event.is_set():
                self.backend, self.active_url = "ffmpeg", self.url
                res = self._run_ffmpeg(self.url)
                ok = res is None
                if res is not None and last_err is None:
                    last_err = res
            if self.stop_event.is_set():
                break
            if ok:
                attempt = 0
                self._set("offline", "Reconnecting")
            else:
                self._set(*(last_err or ("offline", "Stream stopped")))
            if _local_path(self.url) is not None and ok:
                continue  # file reached its end: loop it straight away
            delay = RECONNECT_BACKOFF[min(attempt, len(RECONNECT_BACKOFF) - 1)]
            attempt += 1
            self.stop_event.wait(delay)

    def _run_gst(self, desc: str) -> tuple[str, str] | None:
        """Runs one pipeline until it stops. None = it delivered frames; else (status, message) why it failed."""
        Gst = gst()
        try:
            pipe = Gst.parse_launch(desc)
        except Exception as e:
            return "offline", f"pipeline: {e}"
        self._pipeline = pipe
        sink = pipe.get_by_name("sink")
        bus = pipe.get_bus()
        pipe.set_state(Gst.State.PLAYING)
        got = False
        started = time.monotonic()
        last = started
        try:
            while not self.stop_event.is_set():
                msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if msg is not None:
                    if msg.type == Gst.MessageType.EOS:
                        return None if got else ("offline", "Stream ended")
                    err, dbg = msg.parse_error()
                    return None if got else describe_error(err.message, dbg or "")
                sample = sink.emit("try-pull-sample", 500 * Gst.MSECOND)
                now = time.monotonic()
                if sample is None:
                    limit = STALL_TIMEOUT if got else FIRST_FRAME_TIMEOUT
                    if now - last > limit:
                        return None if got else ("offline", "No video from the camera")
                    continue
                img = self._to_bgr(sample)
                if img is not None:
                    got, last = True, now
                    self._push(img)
            return None
        finally:
            pipe.set_state(Gst.State.NULL)
            self._pipeline = None

    def _to_bgr(self, sample) -> np.ndarray | None:
        Gst = gst()
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        buf = sample.get_buffer()
        t0 = time.perf_counter()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            arr = np.frombuffer(info.data, np.uint8)
            stride = arr.size // h
            rows = arr[: stride * h].reshape(h, stride)[:, : w * 4].reshape(h, w, 4)   # view, no copy
            img = cv2.cvtColor(rows, cv2.COLOR_BGRA2BGR)   # SIMD and GIL-free: ~0.7 ms at 720p (numpy: ~8 ms)
        finally:
            buf.unmap(info)
        self.decode_ms = (time.perf_counter() - t0) * 1000
        self.width, self.height = w, h
        return img

    def _run_ffmpeg(self, url: str) -> tuple[str, str] | None:
        import cv2
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                              "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|probesize;32|analyzeduration;0"
                              "|tls_verify;0|stimeout;10000000")
        path = _local_path(url)
        if path is not None and not Path(path).exists():
            return "error", "Video file not found"
        cap = cv2.VideoCapture(path or url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            return "offline", "Camera not reachable (FFmpeg could not open the stream)"
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        got = False
        try:
            while not self.stop_event.is_set():
                t0 = time.monotonic()
                ok, img = cap.read()
                if not ok or img is None:
                    return None if got else ("offline", "No video from the camera")
                got = True
                self.width, self.height = img.shape[1], img.shape[0]
                self._push(img)
                if path is not None:   # real-time pacing for files
                    time.sleep(max(0.0, 1.0 / fps - (time.monotonic() - t0)))
            return None
        finally:
            cap.release()
