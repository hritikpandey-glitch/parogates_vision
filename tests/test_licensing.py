"""Licence key verification, state/grace logic, enforcement and activation-file checks."""
import base64
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from vision.licensing import (EV_COUNTING, EV_REJECTED, NOT_LICENSED, ActivationFileError, LicenseError,
                              LicenseManager, b64url_decode, compute_state, device_id, iso, logo_ext,
                              validate_activation_file, verify_license_key)

DEV = "a" * 64
DAY = 86400.0


def b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def keypair():
    k = Ed25519PrivateKey.generate()
    return k, k.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)


def make_key(priv, **over) -> str:
    payload = {"lid": 1, "org": "org_x", "name": "Co", "dev": DEV, "cams": 2,
               "events": [EV_COUNTING], "iat": int(time.time()), "exp": int(time.time() + 30 * DAY), **over}
    part = b64url(json.dumps(payload).encode())
    return f"PGL1.{part}.{b64url(priv.sign(f'PGL1.{part}'.encode()))}"


# --- signature ------------------------------------------------------------------------------------------
def test_valid_key_verifies():
    priv, pem = keypair()
    assert verify_license_key(make_key(priv), pem, DEV)["cams"] == 2


def test_tampered_payload_rejected():
    priv, pem = keypair()
    head, part, sig = make_key(priv).split(".")
    forged = json.loads(b64url_decode(part)) | {"cams": 99}
    with pytest.raises(LicenseError) as e:
        verify_license_key(f"{head}.{b64url(json.dumps(forged).encode())}.{sig}", pem, DEV)
    assert e.value.code == "signature"


def test_tampered_signature_rejected():
    priv, pem = keypair()
    head, part, sig = make_key(priv).split(".")
    raw = bytearray(b64url_decode(sig))
    raw[0] ^= 0xFF
    with pytest.raises(LicenseError) as e:
        verify_license_key(f"{head}.{part}.{b64url(bytes(raw))}", pem, DEV)
    assert e.value.code == "signature"


def test_wrong_public_key_rejected():
    priv, _ = keypair()
    _, other_pem = keypair()
    with pytest.raises(LicenseError) as e:
        verify_license_key(make_key(priv), other_pem, DEV)
    assert e.value.code == "signature"


def test_unpadded_base64url_decodes():
    for n in range(1, 8):  # every length mod 4 needs a different amount of padding
        raw = bytes(range(n))
        assert b64url_decode(b64url(raw)) == raw
    priv, pem = keypair()
    for name in ("C", "Co", "Com", "Comp"):  # vary the payload length so each padding case occurs
        key = make_key(priv, name=name)
        assert "=" not in key
        assert verify_license_key(key, pem, DEV)["name"] == name


def test_malformed_key_rejected():
    _, pem = keypair()
    for bad in ("", "PGL1.abc", "XXX1.a.b", "PGL1.!!!.???"):
        with pytest.raises(LicenseError):
            verify_license_key(bad, pem, DEV)


# --- expiry / device ------------------------------------------------------------------------------------
def test_expired_key_rejected():
    priv, pem = keypair()
    with pytest.raises(LicenseError) as e:
        verify_license_key(make_key(priv, exp=int(time.time()) - 1), pem, DEV)
    assert e.value.code == "expired"


def test_other_device_rejected():
    priv, pem = keypair()
    with pytest.raises(LicenseError) as e:
        verify_license_key(make_key(priv, dev="b" * 64), pem, DEV)
    assert e.value.code == "device"


def test_device_id_is_sha256_of_machine_id(tmp_path):
    mid = tmp_path / "machine-id"
    mid.write_text("0123456789abcdef0123456789abcdef\n")
    assert device_id(str(mid)) == hashlib.sha256(b"0123456789abcdef0123456789abcdef").hexdigest()


# --- state / grace --------------------------------------------------------------------------------------
def state(**kw):
    base = dict(has_key=True, local_error=None, cloud_rejected=False, last_verified_at=1000.0, offline=False,
                now=1000.0 + DAY, grace_sec=7 * DAY)
    return compute_state(**(base | kw))


def test_states():
    assert state(has_key=False) == "unlicensed"
    assert state() == "active"
    assert state(offline=True) == "grace"
    assert state(offline=True, now=1000.0 + 7 * DAY - 1) == "grace"
    assert state(offline=True, now=1000.0 + 7 * DAY + 1) == "expired"   # grace period over
    assert state(now=1000.0 + 8 * DAY) == "expired"                     # never re-confirmed (device was off)
    assert state(cloud_rejected=True) == "invalid"
    assert state(local_error="expired") == "expired"
    assert state(local_error="signature") == "invalid"
    assert state(local_error="device") == "invalid"


# --- manager: enforcement -------------------------------------------------------------------------------
@pytest.fixture
def manager(tmp_path: Path):
    mid = tmp_path / "machine-id"
    mid.write_text("test-machine")
    s = SimpleNamespace(data_dir=tmp_path, offline_grace_days=7.0, verify_interval_hours=12.0, api_prefix="/api/v1",
                        cloud_base="", software_version="1.0.0")
    m = LicenseManager(s, directory=tmp_path / "license", machine_id_path=str(mid))
    priv, pem = keypair()

    def install(**over):
        over.setdefault("dev", m.device_id)
        (m.dir / "public-key.pem").write_bytes(pem)
        m._verified_cache = None
        m.record = {"licenseKey": make_key(priv, **over), "lastVerifiedAt": iso(time.time()),
                    # unsigned fields that must NOT be used for enforcement
                    "license": {"maxCameras": 50}, "totalCameras": 50,
                    "events": [{"code": EV_REJECTED, "name": "x"}, {"code": EV_COUNTING, "name": "y"}]}
    m.install = install
    return m


def src(camera_id=None, url="rtsp://cam/1"):
    return SimpleNamespace(cameraId=camera_id, url=url)


def test_unlicensed_device_blocks_jobs(manager):
    assert manager.state() == "unlicensed"
    assert manager.check_job(src(1), set()) == NOT_LICENSED


def test_license_dir_is_private(manager):
    assert (manager.dir.stat().st_mode & 0o777) == 0o700


def test_camera_limit_uses_signed_payload(manager):
    manager.install(cams=2)
    assert manager.state() == "active"
    assert manager.check_job(src(1), set()) is None
    assert manager.check_job(src(2), {"camera:1"}) is None
    assert manager.check_job(src(3), {"camera:1", "camera:2"}) == "Licence allows 2 cameras."
    assert manager.check_job(src(1), {"camera:1", "camera:2"}) is None  # same camera again is not a new one


def test_events_come_from_signed_payload(manager):
    manager.install(events=[EV_COUNTING])
    assert manager.licensed_events() == {EV_COUNTING}  # the unsigned list also has product_rejected
    assert manager.view()["events"] == [{"code": EV_COUNTING, "name": "y"}]


def test_counting_event_required(manager):
    manager.install(events=[EV_REJECTED])
    assert manager.check_job(src(1), set()) == "Licence does not include Product Counting."


def test_expired_licence_blocks_jobs(manager):
    manager.install(exp=int(time.time()) - 10)
    assert manager.state() == "expired"
    assert manager.check_job(src(1), set()) == NOT_LICENSED
    assert manager.licensed_events() == set() and manager.max_cameras() == 0


def test_key_for_other_device_is_invalid(manager):
    manager.install(dev="f" * 64)
    assert manager.state() == "invalid"


def test_view_never_contains_the_key(manager):
    manager.install()
    assert manager.record["licenseKey"] not in json.dumps(manager.view())


def test_invalidation_callback_fires_once(manager):
    manager.install()
    calls = []
    manager.on_invalid = calls.append
    manager._was_valid = True
    manager.record["cloudRejected"] = True
    manager.record["lastError"] = "Your organisation has been suspended."
    manager._after_change()
    manager._after_change()
    assert calls == ["Your organisation has been suspended."]


def test_logout_forgets_everything(manager):
    manager.install()
    manager._save()
    (manager.dir / "logo.png").write_bytes(b"\x89PNG")
    manager._was_valid = True
    stopped = []
    manager.on_invalid = stopped.append
    view = manager.logout()
    assert view["state"] == "unlicensed" and view["organization"] is None
    assert list(manager.dir.iterdir()) == []
    assert stopped == ["Licence removed from this device"]
    assert manager.check_job(src(1), set()) == NOT_LICENSED
    assert manager.verify_now() == "unlicensed"


# --- activation file ------------------------------------------------------------------------------------
def good_file(**over) -> bytes:
    return json.dumps({"type": "parogates-activation", "version": 1, "activationCode": "secret",
                       "cloudUrl": "http://c", **over}).encode()


def test_activation_file_ok():
    assert validate_activation_file(good_file())["activationCode"] == "secret"


@pytest.mark.parametrize("raw", [
    b"not json", b"[1,2]", good_file(type="something-else"), good_file(activationCode=""),
    good_file(pad="x" * 70000), b"\xff\xfe",
])
def test_bad_activation_files_rejected(raw):
    with pytest.raises(ActivationFileError):
        validate_activation_file(raw)


def test_logo_magic_bytes():
    assert logo_ext(b"\x89PNG\r\n\x1a\n....") == "png"
    assert logo_ext(b"\xff\xd8\xff\xe0....") == "jpg"
    assert logo_ext(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "webp"
    assert logo_ext(b"<svg xmlns=...") is None
