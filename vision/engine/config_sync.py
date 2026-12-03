"""GET /edge/config every configPollSeconds with If-None-Match; cached in DATA_DIR/engine/config.json.

The config is the only source of cameras and events. Before it is applied it is limited by the signed licence:
at most `cams` cameras, and only event codes the licence contains.
"""
from __future__ import annotations

import copy
import json
import logging
import threading
import time
from pathlib import Path

from ..licensing import atomic_write
from .edge import EdgeDenied, EdgeError, EdgeOffline

log = logging.getLogger(__name__)

DEFAULT_UPLOAD = {"heartbeatSeconds": 60, "configPollSeconds": 60, "countIntervalSeconds": 60,
                  "previewEveryMinutes": 30, "livePollSeconds": 5, "maxBatch": 10, "snapshotMaxKb": 800}


def effective_config(cfg: dict | None, payload: dict) -> dict:
    """What the device actually runs: the cloud config limited by the signed licence payload."""
    if not cfg:
        return {"version": None, "cameras": [], "deviceEvents": [], "upload": dict(DEFAULT_UPLOAD), "dropped": []}
    out = copy.deepcopy(cfg)
    allowed = set(payload.get("events") or [])
    max_cams = int(payload.get("cams") or 0)
    dropped = []
    cams = []
    for cam in out.get("cameras") or []:
        if len(cams) >= max_cams:
            dropped.append({"camera": cam.get("id"), "reason": f"licence allows {max_cams} cameras"})
            continue
        keep = [e for e in cam.get("events") or [] if e.get("code") in allowed]
        for e in cam.get("events") or []:
            if e.get("code") not in allowed:
                dropped.append({"camera": cam.get("id"), "event": e.get("code"), "reason": "not in the licence"})
        cam["events"] = keep
        cams.append(cam)
    out["cameras"] = cams
    out["deviceEvents"] = [e for e in out.get("deviceEvents") or [] if e.get("code") in allowed]
    out["upload"] = {**DEFAULT_UPLOAD, **(out.get("upload") or {})}
    out["dropped"] = dropped
    return out


def _rules(cam: dict) -> str:
    return json.dumps({k: v for k, v in cam.items() if k != "streamUrl"}, sort_keys=True)


def diff(old: dict | None, new: dict) -> dict:
    """Camera ids added / removed / with a new stream URL / with new rules (events, settings, name, fps)."""
    o = {c["id"]: c for c in (old or {}).get("cameras") or []}
    n = {c["id"]: c for c in new.get("cameras") or []}
    return {
        "added": [i for i in n if i not in o],
        "removed": [i for i in o if i not in n],
        "urlChanged": [i for i in n if i in o and n[i].get("streamUrl") != o[i].get("streamUrl")],
        "rulesChanged": [i for i in n if i in o and n[i].get("streamUrl") == o[i].get("streamUrl")
                         and _rules(n[i]) != _rules(o[i])],
    }


class ConfigSync:
    def __init__(self, edge, licence, directory: Path, on_change):
        self.edge, self.licence = edge, licence
        self.path = Path(directory) / "config.json"
        self.on_change = on_change            # called with the raw config after a new version arrived
        self.raw: dict | None = None
        self.fetched_at: float | None = None
        self.last_error: str | None = None
        self._wake = threading.Event()
        self.stop = threading.Event()
        if self.path.exists():
            try:
                self.raw = json.loads(self.path.read_text())
                self.fetched_at = self.path.stat().st_mtime
                log.info("config loaded from cache", extra={"version": self.raw.get("version"),
                                                            "cameras": len(self.raw.get("cameras") or [])})
            except ValueError:
                log.error("cached config is unreadable; waiting for the cloud")

    @property
    def version(self) -> str | None:
        return (self.raw or {}).get("version")

    def upload(self) -> dict:
        return {**DEFAULT_UPLOAD, **((self.raw or {}).get("upload") or {})}

    def poll(self) -> bool:
        """One fetch. True when a new version was stored."""
        hdr = {"If-None-Match": f'"{self.version}"'} if self.version else {}
        try:
            status, data, _ = self.edge.get("/config", headers=hdr)
        except (EdgeOffline, EdgeDenied, EdgeError) as e:
            self.last_error = e.message
            return False
        self.last_error = None
        self.fetched_at = time.time()
        if status == 304:
            return False
        if not isinstance(data, dict) or "cameras" not in data:
            self.last_error = "cloud sent a config without cameras"
            log.error("invalid config from the cloud")
            return False
        if data.get("version") == self.version:
            return False
        atomic_write(self.path, json.dumps(data, indent=2).encode())
        old = self.raw
        self.raw = data
        log.info("new config", extra={"version": data.get("version"), "cameras": len(data["cameras"]),
                                      "previous": (old or {}).get("version")})
        self.on_change(data)
        return True

    def forget(self):
        """Licence removed: drop the cached config (its cameras belonged to that company)."""
        self.path.unlink(missing_ok=True)
        self.raw = None
        self.fetched_at = None

    def trigger(self):
        self._wake.set()

    def start(self):
        threading.Thread(target=self._loop, daemon=True, name="config-sync").start()

    def _loop(self):
        while not self.stop.is_set():
            if self.licence.is_valid():
                try:
                    self.poll()
                except Exception:
                    log.exception("config poll failed")
            self._wake.wait(float(self.upload()["configPollSeconds"]))
            self._wake.clear()

    def health(self) -> dict:
        return {"version": self.version, "fetchedAt": self.fetched_at,
                "ageSec": int(time.time() - self.fetched_at) if self.fetched_at else None, "lastError": self.last_error}


def apply_stream_overrides(eff: dict, path: Path) -> list[dict]:
    """Device-local camera address fixes (a camera that got a new IP before the portal was updated).
    `path` (JSON): {"<camera id>": {"from": "192.168.168.87", "to": "192.168.168.33"}}. Only the host of the
    stream URL is replaced, and only while the cloud still sends the old one, so updating the portal makes the
    override do nothing. Returns what was applied (for the log)."""
    import re
    try:
        rules = json.loads(Path(path).read_text())
    except FileNotFoundError:
        return []
    except Exception:
        log.exception("stream overrides unreadable", extra={"path": str(path)})
        return []
    done = []
    for cam in eff.get("cameras") or []:
        r = rules.get(cam.get("id")) if isinstance(rules, dict) else None
        url = cam.get("streamUrl") or ""
        if not r or not r.get("from") or not r.get("to"):
            continue
        pat = re.compile(r"^([a-z]+://(?:[^@/]*@)?)" + re.escape(r["from"]) + r"(?=[:/]|$)", re.I)
        new = pat.sub(lambda m: m.group(1) + r["to"], url, count=1)
        if new != url:
            cam["streamUrl"] = new
            done.append({"camera": cam.get("id"), "from": r["from"], "to": r["to"]})
    return done
