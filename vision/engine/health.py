"""Heartbeat, camera previews, live view and device events.

Heartbeat every heartbeatSeconds (a different configVersion in the reply triggers a config fetch). Previews:
on (re)connect and every previewEveryMinutes, a clean frame <= 1280 px. Live view: poll /edge/live every
livePollSeconds; for each listed camera send a frame <= 960 px every frameSeconds, from the decoded frames.
Device events are checked every 30 s against their threshold, with a 300 s default cooldown.
"""
from __future__ import annotations

import base64
import logging
import shutil
import threading
import time

import cv2
import psutil

from .. import telemetry
from .core import encode_jpeg, fit
from .edge import EdgeDenied, EdgeError, EdgeOffline
from .handlers import DEVICE_EVENTS, Result

log = logging.getLogger(__name__)

DEFAULTS = {"high_cpu_usage": 90, "high_gpu_usage": 95, "device_overheating": 85, "low_storage": 10,
            "processing_delay": 50, "network_disconnected": 300}
MAX_MODELS = 20   # the cloud accepts at most 20 health.models entries
MODEL_KEYS = ("detector", "ppe", "pose", "fire", "vehicle", "action", "health", "face")
_BOOT = psutil.boot_time()
RECONNECT_PREVIEW_MIN_SEC = 300


def metrics(data_dir) -> dict:
    du = shutil.disk_usage(data_dir)
    return {"cpuPct": round(psutil.cpu_percent(interval=None)), "gpuPct": telemetry.sampler().value(),
            "ramPct": round(psutil.virtual_memory().percent), "tempC": telemetry.temp_c(),
            "diskFreePct": round(du.free / du.total * 100), "uptimeSeconds": int(time.time() - _BOOT)}


class DeviceMonitor:
    """Device events (cameraId null, no snapshot); each condition must hold on two checks in a row."""

    def __init__(self, settings, edge, spool):
        self.s, self.edge, self.spool = settings, edge, spool
        self.last_fire: dict[str, float] = {}
        self.hits: dict[str, int] = {}
        self.outage_alerted: float | None = None

    def check(self, engine) -> list[tuple[str, dict, Result]]:
        events = (engine.eff or {}).get("deviceEvents") or []
        if not events:
            return []
        m = metrics(self.s.data_dir)
        now = time.time()
        out = []
        for ev in events:
            code, st = ev.get("code"), ev.get("settings") or {}
            thr = st.get("threshold")
            thr = DEFAULTS.get(code) if thr is None else thr
            res = self._evaluate(code, thr, m, engine, now)
            if res is None:
                self.hits[code] = 0
                continue
            self.hits[code] = self.hits.get(code, 0) + 1
            one_shot = code in ("network_disconnected", "ai_model_failure", "database_failure")
            if not one_shot and self.hits[code] < 2:
                continue
            cooldown = float(st.get("cooldownSeconds") or 300)
            if now - self.last_fire.get(code, -1e18) < cooldown:
                continue
            self.last_fire[code] = now
            out.append((code, {"severity": ev.get("severity")}, res))
        return out

    def _evaluate(self, code, thr, m, engine, now) -> Result | None:
        if code == "high_cpu_usage" and m["cpuPct"] > thr:
            return Result(code, int(m["cpuPct"]), 1.0, {"cpuPct": m["cpuPct"], "threshold": thr})
        if code == "high_gpu_usage" and m["gpuPct"] is not None and m["gpuPct"] > thr:
            return Result(code, int(m["gpuPct"]), 1.0, {"gpuPct": m["gpuPct"], "threshold": thr})
        if code == "device_overheating" and m["tempC"] is not None and m["tempC"] > thr:
            return Result(code, int(m["tempC"]), 1.0, {"tempC": m["tempC"], "threshold": thr})
        if code == "low_storage" and m["diskFreePct"] < thr:
            return Result(code, int(m["diskFreePct"]), 1.0, {"diskFreePct": m["diskFreePct"], "threshold": thr})
        if code == "processing_delay":   # threshold = % of the wanted frame rate the engine can't reach
            lag = 0.0
            for rt in list(engine.cams.values()):
                s = rt.stream
                if s is not None and s.status == "online" and rt.needs_detector() and rt.target_fps > 0:
                    lag = max(lag, (rt.target_fps - rt.fps) / rt.target_fps * 100)
            if lag > thr:
                return Result(code, int(lag), 1.0, {"fpsShortfallPct": round(lag), "threshold": thr})
        if code == "ai_model_failure" and engine.detector_errors >= 3:
            return Result(code, None, 1.0, {"model": "detector", "error": (engine.detector_error or "")[:300]})
        if code == "network_disconnected":
            since = self.edge.offline_since
            if since and now - since > thr and self.outage_alerted != since:
                self.outage_alerted = since
                return Result(code, int(now - since), 1.0, {"offlineSeconds": int(now - since),
                                                            "error": self.edge.last_error}, wall=since)
        if code == "database_failure" and self.spool.error:
            return Result(code, None, 1.0, {"error": self.spool.error[:300]})
        return None


class CloudReporter:
    """Heartbeat + previews + live view."""

    def __init__(self, settings, licence, edge, engine, config_sync):
        self.s, self.licence, self.edge, self.engine, self.cfg = settings, licence, edge, engine, config_sync
        self.stop = threading.Event()
        self.last_heartbeat_at: float | None = None
        self.last_heartbeat_error: str | None = None
        self.live: list[str] = []
        self.live_every = 5.0
        self._preview_conn: dict[str, tuple] = {}
        self._preview_at: dict[str, float] = {}
        self._live_at: dict[str, float] = {}

    def start(self):
        threading.Thread(target=self._heartbeat_loop, daemon=True, name="heartbeat").start()
        threading.Thread(target=self._pictures_loop, daemon=True, name="previews").start()

    def _ok(self) -> bool:
        return self.licence.is_valid() and self.engine.running

    # --- heartbeat -----------------------------------------------------------------------------------
    def heartbeat_body(self) -> dict:
        m = metrics(self.s.data_dir)
        faces = self.engine.face_gallery.health() if getattr(self.engine, "face_gallery", None) else None
        reg = getattr(self.engine, "person_registry", None)
        if faces is not None and reg is not None:
            faces = {**faces, "autoPersons": reg.health()}
        return {"softwareVersion": self.s.software_version,
                "health": {**m, "configVersion": self.cfg.version, "models": self.models(),
                           **({"faces": faces} if faces is not None else {})},
                "cameras": self.engine.camera_status()}

    def models(self) -> list[dict]:
        e = self.engine
        out = []
        cams = list(e.cams.values())
        if any(rt.needs_detector() for rt in cams):
            err = e.detector_error if e.detector_errors else None
            out.append({"key": "detector", "status": "error" if err else "running", "fps": e.infer_fps,
                        **({"message": err[:200]} if err else {})})
        if any(rt.needs_stats() for rt in cams):
            out.append({"key": "health", "status": "running"})
        if any(getattr(rt, "faces", None) is not None for rt in cams):
            w = getattr(e, "face_worker", None)
            err = (w.stats.get("lastError") if w else None) if w and w.stats.get("errors") else None
            out.append({"key": "face", "status": "error" if err else "running",
                        **({"message": str(err)[:200]} if err else {})})
        if getattr(e, "fire_model", None) is not None and any(getattr(rt, "fire_scan", False) for rt in cams):
            out.append({"key": "fire", "status": "running"})
        needed = {u.get("model") for rt in cams for u in rt.unsupported if u.get("model") in MODEL_KEYS}
        for key in sorted(needed):
            reasons = sorted({u["event"] for rt in cams for u in rt.unsupported if u.get("model") == key})
            out.append({"key": key, "status": "stopped",
                        "message": f"Not installed on this device; events off: {', '.join(reasons)}"[:200]})
        # Events with no handler (or whose handler could not start): one stopped entry each, never hidden.
        ver = getattr(self.s, "software_version", "?")
        other: dict[str, str] = {}
        for rt in cams:
            for u in rt.unsupported:
                if u.get("model") not in MODEL_KEYS and u.get("event"):
                    other.setdefault(u["event"], u.get("reason") or "not supported")
        for ev in (e.eff or {}).get("deviceEvents") or []:
            code = ev.get("code")
            if code and code not in DEVICE_EVENTS:
                other.setdefault(code, "no handler")
        for code in sorted(other):
            reason = other[code]
            reason = "no handler" if reason.startswith("no handler") else reason
            entry = {"key": code[:30], "status": "stopped", "message": f"{code}: {reason} in software {ver}"[:200]}
            if len(out) >= MAX_MODELS:
                out[-1] = {"key": "events", "status": "stopped",
                           "message": f"{len(other)} events not running, see the device's /health"[:200]}
                break
            out.append(entry)
        return out

    def heartbeat(self) -> bool:
        try:
            _, data, _ = self.edge.post("/heartbeat", self.heartbeat_body())
        except (EdgeOffline, EdgeDenied, EdgeError) as e:
            self.last_heartbeat_error = e.message
            return False
        self.last_heartbeat_at, self.last_heartbeat_error = time.time(), None
        cv = (data or {}).get("configVersion") if isinstance(data, dict) else None
        if cv and cv != self.cfg.version:
            log.info("heartbeat reports a new config", extra={"version": cv})
            self.cfg.trigger()
        return True

    def _heartbeat_loop(self):
        while not self.stop.is_set():
            if self.licence.is_valid():
                try:
                    self.heartbeat()
                except Exception:
                    log.exception("heartbeat failed")
            self.stop.wait(float(self.cfg.upload()["heartbeatSeconds"]))

    # --- previews + live -------------------------------------------------------------------------------
    def _send_picture(self, cam_id: str, img, max_side: int, quality: int) -> bool:
        ok, buf = cv2.imencode(".jpg", fit(img, max_side), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return False
        try:
            self.edge.post(f"/cameras/{cam_id}/preview", {"image": base64.b64encode(buf.tobytes()).decode()})
            return True
        except (EdgeOffline, EdgeDenied, EdgeError) as e:
            log.debug("preview upload failed", extra={"camera": cam_id, "error": e.message})
            return False

    def _pictures_loop(self):
        while not self.stop.is_set():   # who is watching comes from live.LiveManager
            try:
                if self._ok():
                    up = self.cfg.upload()
                    now = time.time()
                    self._previews(now, float(up["previewEveryMinutes"]) * 60)
                    self._live_frames(now)
            except Exception:
                log.exception("picture loop failed")
            self.stop.wait(1.0)

    def _previews(self, now: float, every: float):
        for rt in list(self.engine.cams.values()):
            s = rt.stream
            if s is None or s.status != "online":
                continue
            since = now - self._preview_at.get(rt.id, 0)
            new_stream = self._preview_conn.get(rt.id, (None,))[0] != id(s)      # camera added or URL changed
            reconnected = self._preview_conn.get(rt.id) != (id(s), s.connected_count)
            # a flapping camera (or a looping test file) must not send a preview on every reconnect
            if not (new_stream or since >= every or (reconnected and since >= RECONNECT_PREVIEW_MIN_SEC)):
                continue
            img = s.latest()[1]
            if img is not None and self._send_picture(rt.id, img, 1280, 85):
                self._preview_conn[rt.id], self._preview_at[rt.id] = (id(s), s.connected_count), now

    def _live_frames(self, now: float):
        for cid in self.live:
            rt = self.engine.cams.get(cid)
            if rt is None or rt.stream is None or now - self._live_at.get(cid, 0) < self.live_every:
                continue
            img = rt.stream.latest()[1]
            if img is not None and self._send_picture(cid, img, 960, 70):
                self._live_at[cid] = now

    def health(self) -> dict:
        return {"lastHeartbeatAt": self.last_heartbeat_at, "lastHeartbeatError": self.last_heartbeat_error,
                "liveCameras": self.live}


__all__ = ["CloudReporter", "DeviceMonitor", "encode_jpeg", "metrics"]
