"""Live view at the camera's frame rate, with the AI drawn on the exact frame it ran on.

    RTSP -> hardware decode [t0] -> detector -> tracker -> (engine) -> LiveSink: draw -> JPEG -> upload

The engine hands every analysed frame of a watched camera, with that frame's own tracks, to the camera's
LiveSink. The sink keeps one pending frame (a newer one replaces it: latest frame wins, no backlog), draws on
a resized copy, encodes JPEG and writes it into one long chunked `POST /edge/cameras/{id}/stream?v=2`. Each
frame there is `>IQ` (length incl. the 8 time bytes, t0 ms) + JPEG. Fallback: one POST per frame to
`/edge/cameras/{id}/frame`. Who is watching comes from the long poll `GET /edge/live?wait=25&known=...`.
"""
from __future__ import annotations

import http.client
import logging
import select
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import cv2

from .core import fit
from .edge import EdgeDenied, EdgeError, EdgeOffline
from .overlay import ALERT_SHOW_SEC, clock, draw_live

log = logging.getLogger(__name__)

DEFAULT_STREAM = {"fps": 30, "maxWidth": 960, "jpegQuality": 70, "protocol": 2, "aiEveryFrame": True}
# set from .env (LIVE_MAX_WIDTH / LIVE_JPEG_QUALITY): this device's choice wins over the portal's stream settings
OVERRIDES: dict = {}
REOPEN_DELAY = 0.5
CONNECT_TIMEOUT = 1.0
SEND_TIMEOUT = 2.0
PENDING_MAX = 2
RENDER_WORKERS = 2
PENDING_MAX_AGE_MS = 66      # two frame periods at 30 fps
STATS_EVERY = 10.0


def fast_fit(img, max_side: int):
    """Live-view resize: exact halvings with INTER_AREA (fast path, sharp), then one INTER_LINEAR step. About 3x
    cheaper than a single INTER_AREA resize by a non-integer factor (1920 -> 1280 took ~10 ms)."""
    h, w = img.shape[:2]
    while max(h, w) >= 2 * max_side:
        img = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    s = max_side / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_LINEAR) if s < 1 else img


@dataclass
class LiveFrame:
    img: object               # the decoded frame the AI ran on (never drawn on)
    t0_ms: int                # capture time right after decode
    tracks: list
    overlay: dict
    infer_ms: float | None    # None = boxes predicted by the tracker for this frame
    decode_ms: float
    alert: str | None = None
    seq: int = 0


@dataclass
class Stats:
    t: float = field(default_factory=time.monotonic)
    sent: int = 0
    dropped: int = 0
    decode: float = 0.0
    infer: float = 0.0
    infer_n: int = 0
    predicted: int = 0
    draw: float = 0.0
    encode: float = 0.0
    upload: float = 0.0
    delay: float = 0.0


class StreamConn:
    """One long chunked POST. `send` never buffers more than the frame being written."""

    def __init__(self, url: str, headers: dict):
        u = urlsplit(url)
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        # short timeouts: a stalled uplink is noticed within ~2 s, so live resumes quickly after an outage
        self.conn = cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=CONNECT_TIMEOUT)
        self.path = u.path + (f"?{u.query}" if u.query else "")
        self.headers = headers

    def open(self):
        self.conn.connect()
        self.conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn.sock.settimeout(SEND_TIMEOUT)
        self.conn.putrequest("POST", self.path, skip_accept_encoding=True)
        for k, v in {**self.headers, "Content-Type": "application/octet-stream", "Transfer-Encoding": "chunked"}.items():
            self.conn.putheader(k, v)
        self.conn.endheaders()

    def send(self, t0_ms: int, jpeg: bytes):
        data = struct.pack(">IQ", len(jpeg) + 8, t0_ms) + jpeg
        self.conn.send(b"%x\r\n" % len(data) + data + b"\r\n")

    def replied(self) -> bool:
        """The cloud answered while we were still sending (e.g. "Nobody is watching", or an error)."""
        r, _, _ = select.select([self.conn.sock], [], [], 0)
        return bool(r)

    def response(self) -> tuple[int, str]:
        try:
            resp = self.conn.getresponse()
            body = resp.read(4096).decode("utf-8", "replace")
            return resp.status, body
        except Exception as e:
            return 0, str(e)

    def close(self, finish: bool = True):
        try:
            if finish:
                self.conn.send(b"0\r\n\r\n")
        except Exception:
            pass
        self.conn.close()


class LiveSink:
    """Draw + encode + upload for one watched camera, in its own thread."""

    def __init__(self, camera: dict, edge, licence, stream_cfg: dict, timezone: str | None, upload: bool = True):
        self.camera_id = camera["id"]
        self.camera_name = camera.get("name") or camera["id"]
        self.edge, self.licence = edge, licence
        self.cfg = {**DEFAULT_STREAM, **(stream_cfg or {}), **OVERRIDES}
        self.timezone = timezone
        self.upload = upload              # False: only the local dashboard is watching (no cloud upload)
        self.jpeg: bytes | None = None    # newest drawn frame, for the local MJPEG view
        self.jpeg_seq = 0
        self.cond = threading.Condition()
        self.pending: deque[LiveFrame] = deque()   # newest last; bounded (see offer)
        self.stop_event = threading.Event()
        self.mode = "stream"              # "stream" (v2 chunked) or "frame" (fallback, one POST per frame)
        self.conn: StreamConn | None = None
        self.stats = Stats()
        self.last_report: dict = {}
        self.sent_fps = 0.0
        self.finished_by_cloud = False
        self._last_send = 0.0
        self._sent_times: deque[float] = deque()
        self._t = threading.Thread(target=self._run, daemon=True, name=f"live-{self.camera_id[-8:]}")

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self.stop_event.set()
        with self.cond:
            self.cond.notify_all()
        if self.conn:
            self.conn.close(finish=False)
        self._t.join(timeout=3)

    def update(self, stream_cfg: dict, timezone: str | None, upload: bool = True):
        self.cfg = {**DEFAULT_STREAM, **(stream_cfg or {}), **OVERRIDES}
        self.timezone = timezone
        if self.upload and not upload:
            self._drop_conn()
        self.upload = upload

    def offer(self, f: LiveFrame):
        """Never a growing backlog: at most PENDING_MAX frames wait, and none older than PENDING_MAX_AGE_MS.
        Two slots (not one) absorb the uneven spacing the AI causes (a detected frame is ~20 ms later than the
        predicted one after it) without dropping good frames; the age limit keeps the delay from building up."""
        with self.cond:
            self.pending.append(f)
            while len(self.pending) > PENDING_MAX or \
                    (len(self.pending) > 1 and f.t0_ms - self.pending[0].t0_ms > PENDING_MAX_AGE_MS):
                self.pending.popleft()
                self.stats.dropped += 1
            self.cond.notify()

    def _take(self) -> LiveFrame | None:
        with self.cond:
            now_ms = time.time() * 1000
            while len(self.pending) > 1 and now_ms - self.pending[0].t0_ms > PENDING_MAX_AGE_MS:
                self.pending.popleft()
                self.stats.dropped += 1
            return self.pending.popleft() if self.pending else None

    # --- worker -------------------------------------------------------------------------------------
    def _run(self):
        """Draw + encode run on RENDER_WORKERS threads (a full-HD frame takes longer than one frame period on one
        core); frames are sent strictly in order."""
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(RENDER_WORKERS, thread_name_prefix=f"render-{self.camera_id[-6:]}")
        inflight: deque = deque()
        try:
            while not self.stop_event.is_set():
                if not inflight:
                    with self.cond:
                        self.cond.wait_for(lambda: bool(self.pending) or self.stop_event.is_set(), timeout=1.0)
                while len(inflight) < RENDER_WORKERS:
                    f = self._take()
                    if f is None:
                        break
                    inflight.append((f, pool.submit(self._render, f)))
                if not inflight or self.stop_event.is_set():
                    continue
                f, fut = inflight.popleft()
                self._run_one(f, fut.result())
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            self._drop_conn()

    def _run_one(self, f, rendered):
        # at most stream.fps per second, measured over a sliding second
        now = time.monotonic()
        while self._sent_times and now - self._sent_times[0] > 1.0:
            self._sent_times.popleft()
        if len(self._sent_times) >= float(self.cfg["fps"]):
            self.stop_event.wait(max(0.0, 1.0 - (now - self._sent_times[0])))
        try:
            self._send(f, rendered)
        except Exception as e:
            log.warning("live upload failed; reopening", extra={"camera": self.camera_id, "error": str(e)})
            self._drop_conn()
            self.stop_event.wait(REOPEN_DELAY)
        self._report()

    def _render(self, f: LiveFrame) -> tuple[bytes, float, float]:
        t = time.perf_counter()
        img = fast_fit(f.img, int(self.cfg["maxWidth"]))
        if img is f.img:
            img = img.copy()      # never draw on the frame the AI reads (fit() already returns a new array)
        ai = "pred" if f.infer_ms is None else f"{f.infer_ms:.0f} ms"
        hud = (f"{self.camera_name}", f"{clock(self.timezone, f.t0_ms / 1000)} · {self.sent_fps:.0f} fps · AI {ai}",
               *f.overlay.get("hud", []))
        draw_live(img, f.tracks, zones=f.overlay.get("zones", ()), lines=f.overlay.get("lines", ()),
                  track_text=f.overlay.get("track_text"), notes=f.overlay.get("notes"), alert=f.alert, hud=hud,
                  names=f.overlay.get("names"))
        t1 = time.perf_counter()
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg["jpegQuality"])])
        t2 = time.perf_counter()
        return buf.tobytes(), (t1 - t) * 1000, (t2 - t1) * 1000

    def _send(self, f: LiveFrame, rendered=None):
        jpeg, draw_ms, enc_ms = rendered or self._render(f)
        self.jpeg, self.jpeg_seq = jpeg, self.jpeg_seq + 1
        t = time.perf_counter()
        if not self.upload:
            pass
        elif self.mode == "stream":
            if self.conn is None:
                self._open()
            if self.mode == "stream":
                self.conn.send(f.t0_ms, jpeg)
                if self.conn.replied():
                    self._handle_reply()
        if self.upload and self.mode == "frame":
            self.edge.request("POST", f"/cameras/{self.camera_id}/frame", content=jpeg, timeout=5,
                              headers={"Content-Type": "image/jpeg", "X-Capture-Time": str(f.t0_ms)})
        up_ms = (time.perf_counter() - t) * 1000
        self._last_send = time.monotonic()
        self._sent_times.append(self._last_send)
        s = self.stats
        s.sent += 1
        s.decode += f.decode_ms
        if f.infer_ms is None:
            s.predicted += 1
        else:
            s.infer += f.infer_ms
            s.infer_n += 1
        s.draw += draw_ms
        s.encode += enc_ms
        s.upload += up_ms
        s.delay += time.time() * 1000 - f.t0_ms

    def _open(self):
        url = f"{self.edge.base}/cameras/{self.camera_id}/stream?v=2"
        hdr = {k: v for k, v in self.edge.headers().items() if k != "Content-Type"}
        self.conn = StreamConn(url, hdr)
        self.conn.open()
        log.info("live stream opened", extra={"camera": self.camera_id})

    def _handle_reply(self):
        status, body = self.conn.response()
        self._drop_conn()
        if status in (404, 405, 501):
            self.mode = "frame"
            log.info("cloud has no stream endpoint; sending single frames", extra={"camera": self.camera_id})
        elif status == 401:
            self.licence.verify_now()
        elif status == 403:
            self.licence.mark_rejected(_message(body) or "Live view refused by the cloud")
        elif 200 <= status < 300:
            # "Nobody is watching": stop uploading; the long poll drops the camera too, and the sink keeps
            # drawing only while the local dashboard still shows it
            self.finished_by_cloud = True
            self.upload = False
            log.info("live stream ended by the cloud", extra={"camera": self.camera_id, "detail": _message(body)})
        else:
            raise ConnectionError(f"stream answered HTTP {status}: {_message(body)}")

    def _drop_conn(self):
        if self.conn is not None:
            self.conn.close(finish=False)
            self.conn = None

    def _report(self):
        s = self.stats
        el = time.monotonic() - s.t
        if el < STATS_EVERY:
            return
        n = max(s.sent, 1)
        self.sent_fps = s.sent / el
        self.last_report = {
            "fpsSent": round(s.sent / el, 1), "dropped": s.dropped, "predictedFrames": s.predicted,
            "decodeMs": round(s.decode / n, 1), "inferMs": round(s.infer / max(s.infer_n, 1), 1),
            "drawMs": round(s.draw / n, 1), "encodeMs": round(s.encode / n, 1), "uploadMs": round(s.upload / n, 1),
            "delayMs": round(s.delay / n), "mode": self.mode,
        }
        log.info("live stats", extra={"camera": self.camera_id, **self.last_report})
        self.stats = Stats()


def _message(body: str) -> str:
    import json
    try:
        return json.loads(body).get("message") or ""
    except Exception:
        return body[:200]


class LiveManager:
    """Long-polls who is watching and starts / stops the camera sinks in the engine."""

    def __init__(self, licence, edge, engine, cloud_reporter):
        self.licence, self.edge, self.engine, self.cloud = licence, edge, engine, cloud_reporter
        self.stream_cfg = dict(DEFAULT_STREAM)
        self.stop = threading.Event()
        self.protocol = None              # 2 = streaming, 1 = old preview-every-frameSeconds reply
        self.last_error: str | None = None

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="live-poll").start()

    def _loop(self):
        while not self.stop.is_set():
            if not (self.licence.is_valid() and self.engine.running):
                self.engine.set_watched(set(), self.stream_cfg)
                self.stop.wait(2)
                continue
            known = ",".join(sorted(self.engine.watched_ids()))
            t = time.monotonic()
            try:
                _, data, _ = self.edge.get(f"/live?wait=25&known={known}", timeout=35)
            except (EdgeOffline, EdgeDenied, EdgeError) as e:
                self.last_error = e.message
                self.stop.wait(1.0)       # back within ~2 s of the network returning
                continue
            self.last_error = None
            data = data or {}
            if "streaming" in data:
                self.protocol = 2
                self.stream_cfg = {**DEFAULT_STREAM, **(data.get("stream") or {})}
                self.cloud.live = []
                self.engine.set_watched(set(data.get("streaming") or []), self.stream_cfg)
                if time.monotonic() - t < 1.0 and known == ",".join(sorted(self.engine.watched_ids())):
                    self.stop.wait(1.0)   # the cloud didn't hold the request: don't spin
            else:                         # old cloud: a preview every frameSeconds (health.CloudReporter)
                self.protocol = 1
                self.engine.set_watched(set(), self.stream_cfg)
                self.cloud.live = list(data.get("cameras") or [])
                self.cloud.live_every = float(data.get("frameSeconds") or 5)
                self.stop.wait(float(self.cloud.cfg.upload()["livePollSeconds"]))

    def health(self) -> dict:
        return {"protocol": self.protocol, "stream": self.stream_cfg, "lastError": self.last_error,
                "watching": self.engine.live_health()}
