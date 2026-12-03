"""Local admin password for /setup, /enrol and the troubleshooting endpoints.

Set on first visit to /setup (no default password). Stored as a salted scrypt hash in DATA_DIR/admin.json
(mode 600). A login gives an HttpOnly, SameSite=Strict session cookie, kept in memory for 12 hours.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from pathlib import Path

from fastapi import HTTPException, Request

from .licensing import atomic_write

COOKIE = "pv_admin"
SESSION_SEC = 12 * 3600
MIN_LENGTH = 8
MAX_FAILURES = 10
LOCKOUT_SEC = 300


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


class AdminAuth:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / "admin.json"
        self.sessions: dict[str, float] = {}
        self.failures = 0
        self.locked_until = 0.0
        self.lock = threading.Lock()

    @property
    def password_set(self) -> bool:
        return self.path.exists()

    def set_password(self, password: str):
        if len(password) < MIN_LENGTH:
            raise ValueError(f"Use at least {MIN_LENGTH} characters.")
        salt = secrets.token_bytes(16)
        atomic_write(self.path, json.dumps({"salt": salt.hex(), "hash": _hash(password, salt).hex(),
                                            "algo": "scrypt-16384-8-1"}).encode())
        with self.lock:
            self.sessions.clear()  # a new password logs everyone out

    def check(self, password: str) -> bool:
        with self.lock:
            if time.time() < self.locked_until:
                raise HTTPException(status_code=429, detail="Too many wrong passwords. Try again in 5 minutes.")
        try:
            rec = json.loads(self.path.read_text())
            ok = hmac.compare_digest(_hash(password, bytes.fromhex(rec["salt"])), bytes.fromhex(rec["hash"]))
        except (OSError, ValueError, KeyError):
            ok = False
        with self.lock:
            if ok:
                self.failures = 0
            else:
                self.failures += 1
                if self.failures >= MAX_FAILURES:
                    self.failures, self.locked_until = 0, time.time() + LOCKOUT_SEC
        if not ok:
            time.sleep(1.0)  # slow down guessing
        return ok

    def new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        with self.lock:
            now = time.time()
            self.sessions = {t: exp for t, exp in self.sessions.items() if exp > now}
            self.sessions[token] = now + SESSION_SEC
        return token

    def end_session(self, token: str | None):
        with self.lock:
            self.sessions.pop(token or "", None)

    def logged_in(self, request: Request) -> bool:
        token = request.cookies.get(COOKIE)
        with self.lock:
            exp = self.sessions.get(token or "")
        return exp is not None and exp > time.time()

    def require(self, request: Request):
        """FastAPI dependency."""
        if not self.password_set:
            raise HTTPException(status_code=401, detail="Set the admin password on /setup first.")
        if not self.logged_in(request):
            raise HTTPException(status_code=401, detail="Log in on /setup first.")
