"""Client for the cloud's device API: {CLOUD_URL}/api/v1/edge/*, authenticated with the current licence key.

401 -> verify the licence once and retry; if that fails too, the licence is marked rejected (engine stops).
403 -> organisation suspended / licence revoked: marked rejected, the cloud's message is shown on /setup.
429 -> every edge call pauses for 60 s.   5xx / no network -> EdgeOffline (callers keep their cache / spool).
"""
from __future__ import annotations

import logging
import threading
import time

import httpx

log = logging.getLogger(__name__)

RATE_LIMIT_PAUSE_SEC = 60


class EdgeError(Exception):
    def __init__(self, status: int, message: str, errors: list | None = None):
        super().__init__(message)
        self.status, self.message, self.errors = status, message, errors


class EdgeOffline(EdgeError):
    """Network error, 5xx, or rate-limited: try again later."""


class EdgeDenied(EdgeError):
    """401 after a re-verify, or 403: the device must stop."""


class EdgeClient:
    def __init__(self, settings, licence, transport: httpx.BaseTransport | None = None, timeout: float = 20.0):
        self.s = settings
        self.licence = licence
        self.client = httpx.Client(timeout=timeout, transport=transport)
        self.paused_until = 0.0
        self.lock = threading.Lock()
        self.last_ok_at: float | None = None
        self.last_error: str | None = None
        self.offline_since: float | None = None

    @property
    def base(self) -> str:
        url = (self.licence.record or {}).get("cloudUrl") or self.s.cloud_base
        return f"{url.rstrip('/')}{self.s.api_prefix}/edge"

    def headers(self) -> dict:
        return {"Authorization": f"License {self.licence.license_key() or ''}",
                "X-Device-Id": self.licence.device_id, "Content-Type": "application/json"}

    def request(self, method: str, path: str, json: dict | None = None, headers: dict | None = None,
                _retried: bool = False, timeout: float | None = None,
                content: bytes | None = None) -> tuple[int, object, httpx.Headers]:
        """Returns (status, data, response headers) for 2xx and 304; raises EdgeOffline / EdgeDenied / EdgeError."""
        wait = self.paused_until - time.time()
        if wait > 0:
            raise EdgeOffline(429, f"Rate limited by the cloud; retrying in {int(wait)} s")
        try:
            kw = {"timeout": timeout} if timeout else {}
            r = self.client.request(method, f"{self.base}{path}", json=json, content=content,
                                    headers={**self.headers(), **(headers or {})}, **kw)
        except httpx.HTTPError as e:
            self._offline(f"Cannot reach the cloud: {e}")
            raise EdgeOffline(0, f"Cannot reach the cloud: {e}") from e
        try:
            body = r.json() if r.content else {}
        except ValueError:
            body = {}
        msg = (body.get("message") if isinstance(body, dict) else None) or f"Cloud answered HTTP {r.status_code}"
        if r.status_code == 304 or (200 <= r.status_code < 300 and (not isinstance(body, dict) or body.get("success", True))):
            self.last_ok_at, self.last_error, self.offline_since = time.time(), None, None
            return r.status_code, (body.get("data") if isinstance(body, dict) else body), r.headers
        if r.status_code == 401 and not _retried:
            outcome = self.licence.verify_now()  # the key may just be stale: verify once, then retry
            if outcome == "ok":
                return self.request(method, path, json, headers, _retried=True, timeout=timeout, content=content)
            if outcome == "offline":
                self._offline(msg)
                raise EdgeOffline(401, msg)
        if r.status_code in (401, 403):
            self.last_error = msg
            self.licence.mark_rejected(msg)
            raise EdgeDenied(r.status_code, msg, body.get("errors") if isinstance(body, dict) else None)
        if r.status_code == 429:
            self.paused_until = time.time() + RATE_LIMIT_PAUSE_SEC
            log.warning("edge API rate limited; pausing", extra={"seconds": RATE_LIMIT_PAUSE_SEC, "path": path})
            raise EdgeOffline(429, msg)
        if r.status_code >= 500:
            self._offline(msg)
            raise EdgeOffline(r.status_code, msg)
        self.last_error = msg
        raise EdgeError(r.status_code, msg, body.get("errors") if isinstance(body, dict) else None)

    def _offline(self, msg: str):
        self.last_error = msg
        self.offline_since = self.offline_since or time.time()

    def get(self, path: str, **kw):
        return self.request("GET", path, **kw)

    def get_bytes(self, path: str, max_bytes: int = 15 * 1024 * 1024, timeout: float = 30.0) -> bytes:
        """A binary download (e.g. a face photo). `path` may be "/edge/..." as the cloud lists it, or relative to
        the edge base. A JSON answer {"data": {"image": <base64>}} is accepted too."""
        import base64
        if path.startswith(f"{self.s.api_prefix}/edge"):
            path = path[len(self.s.api_prefix) + 5:]
        elif path.startswith("/edge/"):
            path = path[5:]
        try:
            r = self.client.get(f"{self.base}{path}", headers=self.headers(), timeout=timeout)
        except httpx.HTTPError as e:
            self._offline(f"Cannot reach the cloud: {e}")
            raise EdgeOffline(0, f"Cannot reach the cloud: {e}") from e
        if r.status_code in (401, 403):
            raise EdgeDenied(r.status_code, f"Cloud answered HTTP {r.status_code}")
        if r.status_code >= 500 or r.status_code == 429:
            raise EdgeOffline(r.status_code, f"Cloud answered HTTP {r.status_code}")
        if r.status_code != 200:
            raise EdgeError(r.status_code, f"Cloud answered HTTP {r.status_code}")
        if len(r.content) > max_bytes:
            raise EdgeError(413, "download larger than allowed")
        if "json" in (r.headers.get("content-type") or ""):
            body = r.json()
            data = body.get("data", body) if isinstance(body, dict) else {}
            img = (data or {}).get("image") or (data or {}).get("data")
            if not isinstance(img, str):
                raise EdgeError(502, "photo answer has no image")
            return base64.b64decode(img.split(",", 1)[-1])
        self.last_ok_at, self.last_error, self.offline_since = time.time(), None, None
        return r.content

    def post(self, path: str, json: dict, **kw):
        return self.request("POST", path, json=json, **kw)
