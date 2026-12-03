"""Licence activation and enforcement against the Parogates cloud.

The customer uploads an activation file on /setup; the device trades it for a signed licence key
(`PGL1.<b64url payload>.<b64url Ed25519 signature>`) bound to its machine id. The key is checked offline with
the public key pinned at activation, at start-up and before every job, and re-verified with the cloud every
VERIFY_INTERVAL_HOURS. While the cloud is unreachable the device keeps working for OFFLINE_GRACE_DAYS since
the last successful verify. Enforcement always uses the *signed* payload (cams, events, exp).

States: unlicensed | active | grace | expired | invalid   (jobs run only in active and grace)
"""
from __future__ import annotations

import base64
import calendar
import hashlib
import json
import logging
import os
import random
import re
import socket
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

log = logging.getLogger(__name__)

KEY_PREFIX = "PGL1"
ACTIVATION_TYPE = "parogates-activation"
MAX_ACTIVATION_BYTES = 64 * 1024
MAX_LOGO_BYTES = 2 * 1024 * 1024
VALID_STATES = ("active", "grace")
NOT_LICENSED = "Device is not licensed. Open /setup to activate."
OFFLINE_BACKOFF_SEC = (60, 300, 1800, 3600)   # 1 min, 5 min, 30 min, then hourly
RATE_LIMIT_WAIT_SEC = 900
JITTER_SEC = 600

EV_COUNTING = "product_counting"
EV_REJECTED = "product_rejected"


class LicenseError(Exception):
    """Local verification failed. `code`: format | signature | device | expired."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ActivationFileError(ValueError):
    pass


class CloudError(Exception):
    """The cloud answered with an error (`status` > 0) or could not be reached (`status` == 0)."""

    def __init__(self, status: int, message: str, errors: list | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.errors = errors or []


# --- licence key ------------------------------------------------------------------------------------------
def b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def parse_license_key(key: str) -> tuple[str, dict, bytes]:
    parts = key.strip().split(".") if isinstance(key, str) else []
    if len(parts) != 3 or parts[0] != KEY_PREFIX:
        raise LicenseError("format", "Licence key is malformed")
    try:
        payload = json.loads(b64url_decode(parts[1]))
        sig = b64url_decode(parts[2])
    except (ValueError, TypeError) as e:
        raise LicenseError("format", f"Licence key is malformed: {e}") from e
    if not isinstance(payload, dict):
        raise LicenseError("format", "Licence payload is not an object")
    return parts[1], payload, sig


def load_public_key(pem: str | bytes) -> Ed25519PublicKey:
    key = load_pem_public_key(pem.encode() if isinstance(pem, str) else pem)
    if not isinstance(key, Ed25519PublicKey):
        raise LicenseError("signature", "Cloud public key is not an Ed25519 key")
    return key


def verify_license_key(key: str, public_pem: str | bytes, device_id: str, now: float | None = None) -> dict:
    """Signature, device binding and expiry. Returns the signed payload or raises LicenseError."""
    payload_part, payload, sig = parse_license_key(key)
    try:
        load_public_key(public_pem).verify(sig, f"{KEY_PREFIX}.{payload_part}".encode("ascii"))
    except InvalidSignature as e:
        raise LicenseError("signature", "Licence signature is not valid") from e
    except ValueError as e:
        raise LicenseError("signature", f"Cloud public key cannot be read: {e}") from e
    if payload.get("dev") != device_id:
        raise LicenseError("device", "Licence belongs to a different device")
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or exp <= (time.time() if now is None else now):
        raise LicenseError("expired", "Licence has expired")
    return payload


# --- activation file / device -----------------------------------------------------------------------------
def validate_activation_file(raw: bytes) -> dict:
    if len(raw) > MAX_ACTIVATION_BYTES:
        raise ActivationFileError("Activation file is larger than 64 KB")
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ActivationFileError("Activation file is not valid JSON") from e
    if not isinstance(doc, dict) or doc.get("type") != ACTIVATION_TYPE:
        raise ActivationFileError("This is not a Parogates activation file")
    if not isinstance(doc.get("activationCode"), str) or not doc["activationCode"]:
        raise ActivationFileError("Activation file has no activation code")
    return doc


def device_id(machine_id_path: str = "/etc/machine-id") -> str:
    return hashlib.sha256(Path(machine_id_path).read_text().strip().encode()).hexdigest()


def device_model() -> str:
    try:
        return Path("/proc/device-tree/model").read_bytes().rstrip(b"\0").decode(errors="replace").strip()[:100]
    except OSError:
        return "unknown"


def normalise_cloud_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not re.match(r"^https?://[^/\s]+", u, re.I):
        raise ActivationFileError("Cloud URL must start with http:// or https://")
    return u


def logo_ext(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def atomic_write(path: Path, data: bytes, mode: int = 0o600):
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def iso(ts: float | None) -> str | None:
    return None if ts is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def parse_iso(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return float(calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")))
    except ValueError:
        return None


def compute_state(*, has_key: bool, local_error: str | None, cloud_rejected: bool,
                  last_verified_at: float | None, offline: bool, now: float, grace_sec: float) -> str:
    if not has_key:
        return "unlicensed"
    if cloud_rejected:
        return "invalid"
    if local_error == "expired":
        return "expired"
    if local_error:
        return "invalid"
    if last_verified_at is None or now - last_verified_at > grace_sec:
        return "expired"  # not confirmed by the cloud within the offline grace period
    return "grace" if offline else "active"


def camera_key(source) -> str:
    return f"camera:{source.cameraId}" if source.cameraId is not None else f"url:{source.url}"


# --- manager ----------------------------------------------------------------------------------------------
class LicenseManager:
    def __init__(self, settings, directory: Path | None = None, machine_id_path: str = "/etc/machine-id",
                 on_invalid: Callable[[str], None] | None = None):
        self.s = settings
        self.dir = directory or Path(settings.data_dir) / "license"
        self.dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir, 0o700)
        self.record_path = self.dir / "license.json"
        self.pem_path = self.dir / "public-key.pem"
        self.device_id = device_id(machine_id_path)
        self.on_invalid = on_invalid
        self.lock = threading.RLock()
        self.record: dict | None = None
        self.next_check_at: float | None = None
        self._failures = 0
        self._was_valid = False
        self._verified_cache: tuple[str, dict | None, str | None] | None = None
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        if self.record_path.exists():
            try:
                self.record = json.loads(self.record_path.read_text())
            except ValueError:
                log.error("license.json is unreadable; device is unlicensed")
        st = self.state()
        self._was_valid = st in VALID_STATES
        log.info("licence loaded", extra={"state": st, "deviceId": self.device_id,
                                          "organization": self.org().get("name")})

    # --- local evaluation ---------------------------------------------------------------------------------
    def _local(self) -> tuple[dict | None, str | None, str | None]:
        """(signed payload, error code, error message) for the stored key; cached per key."""
        key = (self.record or {}).get("licenseKey")
        if not key:
            return None, None, None
        if self._verified_cache and self._verified_cache[0] == key:
            payload, code = self._verified_cache[1], self._verified_cache[2]
            if payload is not None and payload["exp"] <= time.time():
                return payload, "expired", "Licence has expired"
            return payload, code, None if code is None else "Licence is not valid on this device"
        try:
            pem = self.pem_path.read_bytes()
        except OSError:
            return None, "signature", "Cloud public key is missing"
        try:
            payload = verify_license_key(key, pem, self.device_id)
            self._verified_cache = (key, payload, None)
            return payload, None, None
        except LicenseError as e:
            if e.code == "expired":
                return parse_license_key(key)[1], "expired", str(e)
            self._verified_cache = (key, None, e.code)
            return None, e.code, str(e)

    def state(self) -> str:
        with self.lock:
            r = self.record or {}
            _, code, _ = self._local()
            return compute_state(has_key=bool(r.get("licenseKey")), local_error=code,
                                 cloud_rejected=bool(r.get("cloudRejected")),
                                 last_verified_at=parse_iso(r.get("lastVerifiedAt")), offline=bool(r.get("offline")),
                                 now=time.time(), grace_sec=self.s.offline_grace_days * 86400)

    def is_valid(self) -> bool:
        return self.state() in VALID_STATES

    def payload(self) -> dict:
        """The signed payload, only while the licence is valid (enforcement source of truth)."""
        with self.lock:
            p, code, _ = self._local()
            return p if p is not None and code is None and self.is_valid() else {}

    def licensed_events(self) -> set[str]:
        return set(self.payload().get("events") or [])

    def max_cameras(self) -> int:
        return int(self.payload().get("cams") or 0)

    def org(self) -> dict:
        return (self.record or {}).get("organization") or {}

    def check_job(self, source, active_cameras: set[str]) -> str | None:
        """Why a new job may not start (None = allowed)."""
        if not self.is_valid():
            return NOT_LICENSED
        if EV_COUNTING not in self.licensed_events():
            return "Licence does not include Product Counting."
        cams = self.max_cameras()
        if camera_key(source) not in active_cameras and len(active_cameras) + 1 > cams:
            return f"Licence allows {cams} cameras."
        return None

    # --- persistence --------------------------------------------------------------------------------------
    def _save(self):
        r = dict(self.record or {})
        r["state"] = self.state()
        self.record = r
        atomic_write(self.record_path, json.dumps(r, indent=2).encode())

    def _apply_cloud_data(self, data: dict, cloud_url: str):
        prev_logo = (self.record or {}).get("logo") or {}
        self.record = {**data, "cloudUrl": cloud_url, "lastVerifiedAt": iso(time.time()), "offline": False,
                       "cloudRejected": False, "lastError": None, "logo": prev_logo}
        self._update_logo()
        self._save()

    def _update_logo(self):
        org = self.org()
        url, updated = org.get("logoUrl"), org.get("logoUpdatedAt")
        cached = self.record.get("logo") or {}
        if not url:
            for f in self.dir.glob("logo.*"):
                f.unlink(missing_ok=True)
            self.record["logo"] = {}
            return
        if cached.get("updatedAt") == updated and cached.get("file") and (self.dir / cached["file"]).exists():
            return
        try:
            with httpx.Client(timeout=20, follow_redirects=True) as c, c.stream("GET", url) as r:
                r.raise_for_status()
                buf = bytearray()
                for chunk in r.iter_bytes():
                    buf += chunk
                    if len(buf) > MAX_LOGO_BYTES:
                        raise ValueError("logo is larger than 2 MB")
            ext = logo_ext(bytes(buf))
            if ext is None:
                raise ValueError("logo is not a PNG, JPG or WEBP image")
            for f in self.dir.glob("logo.*"):
                if f.name != f"logo.{ext}":
                    f.unlink(missing_ok=True)
            atomic_write(self.dir / f"logo.{ext}", bytes(buf), 0o644)
            self.record["logo"] = {"file": f"logo.{ext}", "updatedAt": updated}
            log.info("organisation logo updated", extra={"file": f"logo.{ext}", "bytes": len(buf)})
        except Exception as e:  # keep the cached logo (if any); the name is the fallback
            log.warning("logo download failed", extra={"error": str(e)})

    def logo_path(self) -> Path | None:
        f = ((self.record or {}).get("logo") or {}).get("file")
        p = self.dir / f if f else None
        return p if p and p.exists() else None

    # --- cloud calls --------------------------------------------------------------------------------------
    def _call(self, url: str, body: dict) -> dict:
        try:
            with httpx.Client(timeout=20) as c:
                r = c.post(url, json=body)
        except httpx.HTTPError as e:
            raise CloudError(0, f"Cannot reach the cloud: {e}") from e
        try:
            j = r.json()
        except ValueError:
            j = {}
        if r.status_code >= 400 or not j.get("success", False):
            raise CloudError(r.status_code if r.status_code >= 400 else 502,
                             j.get("message") or f"Cloud answered HTTP {r.status_code}", j.get("errors"))
        return j.get("data") or {}

    def _public_key_for(self, cloud_url: str, data: dict) -> bytes:
        pem = data.get("publicKey")
        if not pem:
            try:
                with httpx.Client(timeout=20) as c:
                    r = c.get(f"{cloud_url}{self.s.api_prefix}/licensing/public-key")
                    r.raise_for_status()
                    pem = (r.json().get("data") or {}).get("publicKey")
            except (httpx.HTTPError, ValueError) as e:
                raise CloudError(0, f"Cannot fetch the cloud public key: {e}") from e
        if not pem:
            raise CloudError(502, "Cloud did not provide its public key")
        return pem.encode()

    def activate(self, cloud_url: str | None, raw_file: bytes) -> dict:
        doc = validate_activation_file(raw_file)
        base = normalise_cloud_url(cloud_url or doc.get("cloudUrl") or self.s.cloud_base)
        body = {"activationFile": doc, "device": {"deviceId": self.device_id, "hostname": socket.gethostname(),
                                                  "model": device_model(), "softwareVersion": self.s.software_version}}
        data = self._call(f"{base}{self.s.api_prefix}/licensing/activate", body)
        pem = self._public_key_for(base, data)
        try:
            verify_license_key(data.get("licenseKey") or "", pem, self.device_id)
        except LicenseError as e:
            raise CloudError(502, f"The cloud issued a licence this device cannot accept: {e}") from e
        with self.lock:
            atomic_write(self.pem_path, pem, 0o644)  # pinned: verify responses must be signed by this key
            self._verified_cache = None
            self._failures = 0
            self._apply_cloud_data(data, base)
            self.s.cloud_url = base
        log.info("licence activated", extra={"organization": self.org().get("name"),
                                             "licenseId": (data.get("license") or {}).get("id")})
        self._after_change()
        self._schedule_next(self._interval())
        return self.view()

    def verify_now(self) -> str:
        """One verify round. Returns ok | offline | rate_limited | rejected | unlicensed."""
        with self.lock:
            r = self.record
            if not r or not r.get("licenseKey"):
                return "unlicensed"
            key, base = r["licenseKey"], r.get("cloudUrl") or self.s.cloud_base
        outcome = "ok"
        try:
            data = self._call(f"{base}{self.s.api_prefix}/licensing/verify", {"licenseKey": key, "deviceId": self.device_id})
            try:
                verify_license_key(data.get("licenseKey") or "", self.pem_path.read_bytes(), self.device_id)
            except (LicenseError, OSError) as e:
                raise CloudError(502, f"Cloud returned a licence that does not verify: {e}") from e
            with self.lock:
                if (self.record or {}).get("licenseKey") != key:
                    return "unlicensed"  # logged out (or replaced) while the cloud call was in flight
                self._apply_cloud_data(data, base)
                self._failures = 0
            log.info("licence verified", extra={"expiresAt": (data.get("license") or {}).get("expiresAt")})
        except CloudError as e:
            with self.lock:
                if (self.record or {}).get("licenseKey") != key:
                    return "unlicensed"
                self.record["lastError"] = e.message
                self.record["lastAttemptAt"] = iso(time.time())
                if e.status in (401, 403):
                    outcome = "rejected"
                    self.record["cloudRejected"] = True
                elif e.status == 429:
                    outcome = "rate_limited"
                else:  # network error, 5xx or anything unexpected: offline grace applies
                    outcome = "offline"
                    self.record["offline"] = True
                    self._failures += 1
                self._save()
            log.warning("licence verify failed", extra={"outcome": outcome, "status": e.status, "error": e.message})
        self._after_change()
        return outcome

    def license_key(self) -> str | None:
        """The newest key (verify replaces it), for the edge API's Authorization header."""
        with self.lock:
            return (self.record or {}).get("licenseKey")

    def mark_rejected(self, message: str):
        """An edge call answered 403 (or 401 twice): stop like a rejected verify; the 12 h verify keeps running."""
        with self.lock:
            if not self.record:
                return
            self.record["cloudRejected"] = True
            self.record["lastError"] = message
            self.record["lastAttemptAt"] = iso(time.time())
            self._save()
        log.warning("cloud rejected the device", extra={"error": message})
        self._after_change()

    def logout(self) -> dict:
        """Forget the licence on this device: key, pinned public key and logo. Running jobs stop. The cloud keeps
        the licence bound to this device until an admin resets it."""
        with self.lock:
            had = bool((self.record or {}).get("licenseKey"))
            for f in (self.record_path, self.pem_path, *self.dir.glob("logo.*")):
                f.unlink(missing_ok=True)
            self.record = None
            self._verified_cache = None
            self._failures = 0
        log.warning("licence removed from this device (logout)", extra={"hadLicence": had})
        if self._was_valid:
            self._was_valid = False
            if self.on_invalid:
                self.on_invalid("Licence removed from this device")
        return self.view()

    # --- state changes / scheduling -----------------------------------------------------------------------
    def _after_change(self):
        valid = self.is_valid()
        if self._was_valid and not valid:
            reason = (self.record or {}).get("lastError") or f"Licence is {self.state()}"
            log.error("licence no longer valid: stopping jobs", extra={"state": self.state(), "reason": reason})
            if self.on_invalid:
                self.on_invalid(reason)
        self._was_valid = valid

    def _interval(self) -> float:
        return self.s.verify_interval_hours * 3600 + random.uniform(-JITTER_SEC, JITTER_SEC)

    def _schedule_next(self, delay: float):
        self.next_check_at = time.time() + max(delay, 1)
        self._wake.set()

    def start(self):
        self.next_check_at = time.time()  # verify at start-up
        self._thread = threading.Thread(target=self._loop, daemon=True, name="licence")
        self._thread.start()

    def _loop(self):
        while True:
            self._wake.wait(min(60.0, max(self.next_check_at - time.time(), 0.5)))
            self._wake.clear()
            try:
                if time.time() >= self.next_check_at:
                    outcome = self.verify_now()
                    if outcome == "offline":
                        delay = OFFLINE_BACKOFF_SEC[min(self._failures, len(OFFLINE_BACKOFF_SEC)) - 1]
                    elif outcome == "rate_limited":
                        delay = RATE_LIMIT_WAIT_SEC
                    else:
                        delay = self._interval()
                    self.next_check_at = time.time() + delay
                else:
                    self._after_change()  # local expiry / end of grace while waiting
            except Exception:
                log.exception("licence loop error")
                self.next_check_at = time.time() + 300

    # --- views --------------------------------------------------------------------------------------------
    def view(self) -> dict:
        """Everything /setup shows. Never contains the licence key."""
        with self.lock:
            r = self.record or {}
            st = self.state()
            signed, _, local_msg = self._local()
            signed = signed or {}
            codes = set(signed.get("events") or [])
            events = [e for e in (r.get("events") or []) if e.get("code") in codes]
            last_ok = parse_iso(r.get("lastVerifiedAt"))
            lic = r.get("license") or {}
            return {
                "state": st,
                "licensed": st in VALID_STATES,
                "deviceId": self.device_id,
                "cloudUrl": r.get("cloudUrl") or self.s.cloud_base or None,
                "organization": r.get("organization"),
                "license": {"id": signed.get("lid", lic.get("id")), "status": lic.get("status"),
                            "issuedAt": iso(signed["iat"]) if signed.get("iat") else lic.get("issuedAt"),
                            "expiresAt": iso(signed["exp"]) if signed.get("exp") else None,
                            "maxCameras": signed.get("cams")} if r.get("licenseKey") else None,
                "totalCameras": r.get("totalCameras"),
                "events": events,
                "industries": signed.get("ind") or [],
                "lastVerifiedAt": r.get("lastVerifiedAt"),
                "lastAttemptAt": r.get("lastAttemptAt"),
                "graceEndsAt": iso(last_ok + self.s.offline_grace_days * 86400) if last_ok and r.get("offline") else None,
                "nextCheckAt": iso(self.next_check_at),
                "lastError": r.get("lastError") or local_msg,
                "hasLogo": self.logo_path() is not None,
            }

    def health(self, cameras_in_use: int) -> dict:
        with self.lock:
            st = self.state()
            p = self.payload()
            org = self.org()
            return {
                "licensed": st in VALID_STATES, "state": st,
                "organization": {"id": org.get("id"), "name": org.get("name")} if org else None,
                "expiresAt": iso(p["exp"]) if p.get("exp") else None,
                "maxCameras": p.get("cams", 0), "camerasInUse": cameras_in_use,
                "events": sorted(p.get("events") or []),
                "lastVerifiedAt": (self.record or {}).get("lastVerifiedAt"),
            }
