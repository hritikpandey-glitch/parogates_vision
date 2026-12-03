"""TEST STUB of the Parogates cloud licensing API, so activation and verification can be tested offline.

Implements what the AI server calls:
  GET  /api/v1/health
  GET  /api/v1/licensing/public-key
  POST /api/v1/licensing/activate        {activationFile, device}
  POST /api/v1/licensing/verify          {licenseKey, deviceId}
  GET  /api/v1/organizations/logo/{org}  PNG
  GET  /api/v1/edge/config               ETag / If-None-Match -> 304
  POST /api/v1/edge/heartbeat | /edge/incidents | /edge/cameras/{id}/preview
  GET  /api/v1/edge/live?wait=25&known=   v2 long poll (when /mock/live set "streaming")
  POST /api/v1/edge/cameras/{id}/stream?v=2   chunked >IQ+JPEG frames;  /edge/cameras/{id}/frame fallback
Test controls (no auth):
  POST /mock/orgs                        {name, cams?, events?, status?} -> activation file (also written to disk)
  POST /mock/orgs/{org}/suspend | approve | reset | revoke
  POST /mock/fail?status=503&count=3     answer the next N verify calls with this status (0 = drop connection)
  PUT  /mock/orgs/{org}/config           {timezone?, cameras, deviceEvents?, upload?} -> new config version
  POST /mock/live/{org}                  {cameras: [...], frameSeconds?}
  POST /mock/edge/fail?status=503&count=3   answer the next N edge calls with this status
  GET  /mock/edge/state                  heartbeats, previews, incidents received
  GET  /mock/edge/live-stats             fps and delay (now - t0) per streamed camera
  GET  /mock/state

At start-up one approved test company is created and its file written to mock_cloud/activation-test.json.
Run:  ./venv/bin/python -m uvicorn mock_cloud.app:app --host 0.0.0.0 --port 5050
"""
from __future__ import annotations

import asyncio
import base64
import io
import struct
import json
import os
import secrets
import time
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("MOCK_CLOUD_URL", "http://127.0.0.1:5050")
API = "/api/v1"

EVENTS = {
    "product_counting": ("Product Counting", "Count products passing a line or zone", "production", "Production & Quality"),
    "product_rejected": ("Product Rejected", "Flag items that match no registered product", "production", "Production & Quality"),
    "ppe_detection": ("PPE Detection", "Hard hats, vests, gloves", "safety", "Health & Safety"),
    "fire_smoke": ("Fire & Smoke", "Early fire and smoke warning", "safety", "Health & Safety"),
    "intrusion": ("Intrusion", "People in restricted zones", "security", "Security"),
    "person_counting": ("Person Counting", "People crossing a line", "office", "Offices & Corporate"),
    "head_count": ("Head Count", "People in the area now", "office", "Offices & Corporate"),
    "office_grouping": ("Office Grouping", "Groups standing together", "office", "Offices & Corporate"),
    "desk_working_time": ("Desk Working Time", "Time seated at a desk", "office", "Offices & Corporate"),
    "queue_too_long": ("Queue Too Long", "Too many people waiting", "restaurant", "Restaurants & Hotels"),
    "camera_offline": ("Camera Offline", "No video from a camera", "health", "Camera Health"),
    "camera_blurred": ("Camera Blurred", "Image out of focus", "health", "Camera Health"),
    "low_light": ("Low Light", "Image too dark", "health", "Camera Health"),
    "high_cpu_usage": ("High CPU Usage", "Device CPU above threshold", "device", "Device"),
    "network_disconnected": ("Network Disconnected", "Device lost the cloud", "device", "Device"),
}
KIND = {"person_counting": "count", "head_count": "count", "desk_working_time": "count"}

KEY = Ed25519PrivateKey.generate()
PUBLIC_PEM = KEY.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()

app = FastAPI(title="Parogates cloud licensing stub")
orgs: dict[str, dict] = {}
licences: dict[int, dict] = {}
fail = {"status": 0, "count": 0}


def ok(data, message="OK"):
    return {"success": True, "message": message, "data": data}


def err(status, message, errors=None):
    body = {"success": False, "message": message}
    if errors:
        body["errors"] = errors
    return JSONResponse(status_code=status, content=body)


def b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def b64url_decode(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(ts))


def sign(lic: dict, org: dict) -> str:
    payload = {"lid": lic["id"], "org": org["id"], "name": org["name"], "dev": lic["deviceId"],
               "cams": org["cams"], "ind": ["office", "restaurant"], "events": org["events"],
               "iat": int(time.time()), "exp": int(lic["exp"])}
    part = b64url(json.dumps(payload, separators=(",", ":")).encode())
    return f"PGL1.{part}.{b64url(KEY.sign(f'PGL1.{part}'.encode()))}"


def new_org(name: str, cams: int = 8, events: list[str] | None = None, status: str = "approved") -> dict:
    oid = "org_" + secrets.token_hex(9)
    org = {"id": oid, "name": name, "email": "ops@example.co.za", "phone": "+27 11 555 0100",
           "taxNumber": "4123456789", "ownerName": "Test Owner", "employeesCount": 250,
           "address": {"line": "12 Mill Road", "city": "Johannesburg", "province": "Gauteng", "postalCode": "2001",
                       "country": "South Africa"},
           "status": status, "cams": cams, "events": events or list(EVENTS),
           "code": secrets.token_urlsafe(24), "logoAt": time.time(),
           "config": {"timezone": "Africa/Johannesburg", "utcOffset": "+02:00", "cameras": [], "deviceEvents": []},
           "live": {"cameras": [], "frameSeconds": 5}}
    orgs[oid] = org
    return org


def activation_file(org: dict) -> dict:
    return {"type": "parogates-activation", "version": 1, "cloudUrl": BASE,
            "activateUrl": f"{BASE}{API}/licensing/activate",
            "organization": {"id": org["id"], "name": org["name"], "email": org["email"]},
            "activationCode": org["code"], "issuedAt": iso(time.time()),
            "instructions": "Upload this file on the AI server's /setup page."}


def org_status_error(org: dict, lic: dict | None):
    if org["status"] == "pending":
        return err(403, "Your organisation is pending approval")
    if org["status"] == "suspended":
        return err(403, "Your organisation has been suspended. Contact Parogates support.")
    if lic and lic["status"] == "revoked":
        return err(403, "This licence has been revoked")
    if lic and lic["exp"] <= time.time():
        return err(403, "This licence has expired")
    return None


def data_for(lic: dict, org: dict) -> dict:
    return {
        "licenseKey": sign(lic, org),
        "license": {"id": lic["id"], "status": lic["status"], "issuedAt": iso(lic["issued"]), "expiresAt": iso(lic["exp"]),
                    "deviceId": lic["deviceId"], "maxCameras": org["cams"]},
        "organization": {k: org[k] for k in ("id", "name", "email", "phone", "taxNumber", "ownerName",
                                             "employeesCount", "address")}
        | {"logoUrl": f"{BASE}{API}/organizations/logo/{org['id']}?v={int(org['logoAt'] * 1000)}",
           "logoUpdatedAt": iso(org["logoAt"])},
        "totalCameras": org["cams"],
        "events": [{"code": c, "name": EVENTS[c][0], "description": EVENTS[c][1], "category": EVENTS[c][2],
                    "categoryName": EVENTS[c][3]} for c in org["events"] if c in EVENTS],
        "publicKey": PUBLIC_PEM,
        "verifyUrl": f"{BASE}{API}/licensing/verify",
    }


@app.on_event("startup")
def seed():
    org = new_org("Golden Fields Oils (Pty) Ltd")
    (HERE / "activation-test.json").write_text(json.dumps(activation_file(org), indent=2))
    print(f"[mock-cloud] test company {org['id']} -> mock_cloud/activation-test.json", flush=True)


@app.get(f"{API}/health")
def health():
    return ok({"status": "ok"})


@app.get(f"{API}/licensing/public-key")
def public_key():
    return ok({"algorithm": "Ed25519", "publicKey": PUBLIC_PEM})


@app.post(f"{API}/licensing/activate")
async def activate(request: Request):
    body = await request.json()
    f, dev = body.get("activationFile") or {}, body.get("device") or {}
    errors = []
    if f.get("type") != "parogates-activation":
        errors.append({"field": "activationFile.type", "message": "must be parogates-activation"})
    did = str(dev.get("deviceId") or "")
    if not 8 <= len(did) <= 128:
        errors.append({"field": "device.deviceId", "message": "must be 8-128 characters"})
    if errors:
        return err(400, "Invalid request", errors)
    org = next((o for o in orgs.values() if o["code"] and secrets.compare_digest(o["code"], str(f.get("activationCode")))), None)
    if org is None:
        return err(401, "This activation file is not valid. Download a new one from the cloud.")
    lic = next((l for l in licences.values() if l["org"] == org["id"] and l["status"] != "reset"), None)
    if (e := org_status_error(org, lic)) is not None:
        return e
    if lic and lic["deviceId"] != did:
        return err(409, "This licence is already activated on another device")
    if lic is None:
        lid = len(licences) + 1
        lic = {"id": lid, "org": org["id"], "deviceId": did, "status": "active", "issued": time.time(),
               "exp": time.time() + 365 * 86400}
        licences[lid] = lic
    print(f"[mock-cloud] activated licence {lic['id']} for {org['name']} on {did[:12]}… ({dev.get('model')})", flush=True)
    return ok(data_for(lic, org), "Device activated")


@app.post(f"{API}/licensing/verify")
async def verify(request: Request):
    if fail["count"] > 0:
        fail["count"] -= 1
        if fail["status"] == 0:
            raise ConnectionResetError  # uvicorn drops the connection: looks like a network error
        return err(fail["status"], f"Simulated HTTP {fail['status']}")
    body = await request.json()
    key, did = str(body.get("licenseKey") or ""), str(body.get("deviceId") or "")
    try:
        _, part, sig = key.split(".")
        KEY.public_key().verify(b64url_decode(sig), f"PGL1.{part}".encode())
        payload = json.loads(b64url_decode(part))
    except Exception:
        return err(401, "Invalid licence key")
    lic = licences.get(payload.get("lid"))
    if lic is None:
        return err(401, "Licence not found")
    if lic["status"] == "reset":
        return err(403, "This licence was reset. Upload the new activation file.")
    if lic["deviceId"] != did or payload.get("dev") != did:
        return err(403, "This licence is bound to a different device")
    org = orgs[lic["org"]]
    if (e := org_status_error(org, lic)) is not None:
        return e
    return ok(data_for(lic, org), "Licence verified")


@app.get(f"{API}/organizations/logo/{{org_id}}")
def logo(org_id: str):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (128, 128), (42, 120, 214))
    d = ImageDraw.Draw(img)
    d.ellipse((24, 24, 104, 104), fill=(250, 178, 25))
    d.rectangle((54, 30, 74, 98), fill=(42, 120, 214))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return Response(buf.getvalue(), media_type="image/png")


# --- test controls ----------------------------------------------------------------------------------------
@app.post("/mock/orgs")
async def mock_new_org(request: Request):
    b = await request.json()
    org = new_org(b.get("name") or "Test Company", int(b.get("cams") or 8), b.get("events"), b.get("status") or "approved")
    return activation_file(org)


@app.post("/mock/orgs/{org_id}/{action}")
def mock_org_action(org_id: str, action: str):
    org = orgs.get(org_id)
    if org is None:
        return err(404, "no such org")
    if action in ("suspend", "approve"):
        org["status"] = "suspended" if action == "suspend" else "approved"
    elif action in ("reset", "revoke"):
        for l in licences.values():
            if l["org"] == org_id and l["status"] == "active":
                l["status"] = "reset" if action == "reset" else "revoked"
        if action == "reset":
            org["code"] = secrets.token_urlsafe(24)
            return activation_file(org)
    else:
        return err(400, f"unknown action {action}")
    return ok({"org": org_id, "status": org["status"]})


@app.post("/mock/fail")
def mock_fail(status: int = 503, count: int = 1):
    fail.update(status=status, count=count)
    return fail


@app.get("/mock/state")
def mock_state():
    return {"orgs": {k: {kk: v[kk] for kk in ("name", "status", "cams", "events")} for k, v in orgs.items()},
            "licences": licences, "fail": fail}


# --- edge API ---------------------------------------------------------------------------------------------
edge_fail = {"status": 0, "count": 0}
edge_seen: dict[str, dict] = {}          # incident id -> incident (dedupe)
edge_log = {"heartbeats": [], "previews": {}, "incidents": [], "rejected": [], "configGets": 0}


def edge_auth(request: Request):
    """(org, lic) or an error response. 401 = bad key; 403 = suspended / revoked / expired / reset."""
    auth = request.headers.get("authorization") or ""
    did = request.headers.get("x-device-id") or ""
    if not auth.startswith("License "):
        return None, err(401, "Missing licence key")
    try:
        _, part, sig = auth[8:].split(".")
        KEY.public_key().verify(b64url_decode(sig), f"PGL1.{part}".encode())
        payload = json.loads(b64url_decode(part))
    except Exception:
        return None, err(401, "Invalid licence key")
    lic = licences.get(payload.get("lid"))
    if lic is None or payload.get("dev") != did or lic["deviceId"] != did:
        return None, err(401, "Licence is not valid for this device")
    if lic["status"] == "reset":
        return None, err(403, "This licence was reset. Upload the new activation file.")
    org = orgs[lic["org"]]
    if (e := org_status_error(org, lic)) is not None:
        return None, e
    return (org, lic), None


def edge_failing():
    if edge_fail["count"] > 0:
        edge_fail["count"] -= 1
        return err(edge_fail["status"], f"Simulated HTTP {edge_fail['status']}")
    return None


def org_config(org: dict) -> dict:
    cfg = org["config"]
    body = {"organization": {"id": org["id"], "name": org["name"]}, "maxCameras": org["cams"], **cfg,
            "upload": {"heartbeatSeconds": 60, "configPollSeconds": 60, "countIntervalSeconds": 60,
                       "previewEveryMinutes": 30, "livePollSeconds": 5, "maxBatch": 10, "snapshotMaxKb": 800,
                       **(cfg.get("upload") or {})}}
    body.pop("version", None)
    import hashlib
    body["version"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    return body


@app.get(f"{API}/edge/config")
def edge_config(request: Request):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    if (f := edge_failing()) is not None:
        return f
    edge_log["configGets"] += 1
    body = org_config(ctx[0])
    if request.headers.get("if-none-match", "").strip('"') == body["version"]:
        return Response(status_code=304, headers={"ETag": f'"{body["version"]}"'})
    return JSONResponse(ok(body), headers={"ETag": f'"{body["version"]}"'})


@app.post(f"{API}/edge/heartbeat")
async def edge_heartbeat(request: Request):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    if (f := edge_failing()) is not None:
        return f
    edge_log["heartbeats"].append({"at": iso(time.time()), **(await request.json())})
    del edge_log["heartbeats"][:-50]
    return ok({"configVersion": org_config(ctx[0])["version"], "serverTime": iso(time.time())})


@app.post(f"{API}/edge/incidents")
async def edge_incidents(request: Request):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    if (f := edge_failing()) is not None:
        return f
    org = ctx[0]
    items = (await request.json()).get("incidents") or []
    if len(items) > 10:
        return err(400, "Too many incidents in one batch", [{"field": "incidents", "message": "at most 10"}])
    cams = {c["id"]: c for c in org["config"]["cameras"]}
    dev_events = {d["code"] for d in org["config"].get("deviceEvents") or []}
    accepted, dups, rejected = [], [], []
    now = time.time()
    for it in items:
        iid = it.get("id")
        if iid in edge_seen:
            dups.append(iid)
            continue
        code, cam_id = it.get("eventCode"), it.get("cameraId")
        reason = None
        try:
            t = calendar_parse(it.get("occurredAt"))
        except Exception:
            t = None
        if code not in org["events"]:
            reason = "Event is not in this licence"
        elif cam_id is None and code not in dev_events:
            reason = "Event is not enabled on this device"
        elif cam_id is not None and cam_id not in cams:
            reason = "Unknown camera"
        elif cam_id is not None and code not in {ev["code"] for ev in cams[cam_id].get("events") or []}:
            reason = "Event is not enabled on this camera"
        elif KIND.get(code) == "count" and it.get("value") is None:
            reason = "Counting events need a value"
        elif t is None or t < now - 30 * 86400 or t > now + 300:
            reason = "occurredAt is too old or in the future"
        if reason:
            rejected.append({"id": iid, "reason": reason})
            edge_log["rejected"].append({"id": iid, "eventCode": code, "reason": reason})
            continue
        edge_seen[iid] = it
        accepted.append(iid)
        edge_log["incidents"].append({k: v for k, v in it.items() if k != "snapshot"} | {"hasSnapshot": bool(it.get("snapshot"))})
    return ok({"accepted": accepted, "duplicates": dups, "rejected": rejected})


def calendar_parse(s: str) -> float:
    import calendar
    return calendar.timegm(time.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")) + float("0." + s[20:23])


@app.post(f"{API}/edge/cameras/{{cam_id}}/preview")
async def edge_preview(cam_id: str, request: Request):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    img = base64.b64decode((await request.json()).get("image") or "")
    if not img.startswith(b"\xff\xd8"):
        return err(400, "image must be a base64 JPEG")
    p = edge_log["previews"].setdefault(cam_id, {"count": 0})
    p.update(count=p["count"] + 1, bytes=len(img), at=iso(time.time()))
    return ok({"cameraId": cam_id})


@app.get(f"{API}/edge/live")
async def edge_live(request: Request, wait: int = 0, known: str = ""):
    """v1 ({cameras, frameSeconds}) unless the org's live state has "streaming": then a v2 long poll that
    answers as soon as the watched set differs from `known`, or after `wait` seconds."""
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    org = ctx[0]
    if "streaming" not in org["live"]:
        return ok(org["live"])
    known_set = {k for k in known.split(",") if k}
    deadline = time.time() + min(max(wait, 0), 30)
    while time.time() < deadline and set(org["live"]["streaming"]) == known_set:
        await asyncio.sleep(0.2)
    lv = org["live"]
    return ok({"streaming": lv["streaming"], "stream": {"fps": 30, "maxWidth": 960, "jpegQuality": 70, "protocol": 2,
                                                       "aiEveryFrame": True, **(lv.get("stream") or {})}})


live_stats: dict[str, dict] = {}


@app.post(f"{API}/edge/cameras/{{cam_id}}/stream")
async def edge_stream(cam_id: str, request: Request, v: int = 2):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    org = ctx[0]
    st = live_stats[cam_id] = {"opened": iso(time.time()), "frames": 0, "bytes": 0, "recent": [], "delays": [],
                               "windows": []}
    buf = b""
    last_watched = time.time()
    last_save = 0.0
    async for chunk in request.stream():
        buf += chunk
        while len(buf) >= 12:
            n = struct.unpack(">I", buf[:4])[0]
            if len(buf) < 4 + n:
                break
            t0 = struct.unpack(">Q", buf[4:12])[0]
            jpeg, buf = buf[12:4 + n], buf[4 + n:]
            now = time.time()
            st["frames"] += 1
            st["bytes"] += len(jpeg)
            st["recent"] = [x for x in st["recent"] if now - x < 5] + [now]
            st["delays"] = (st["delays"] + [now * 1000 - t0])[-150:]
            if now - last_save > 2 and jpeg[:2] == b"\xff\xd8":
                last_save = now
                (HERE / f"live_{cam_id}.jpg").write_bytes(jpeg)
            if not st["windows"] or now - st["windows"][-1]["at"] >= 30:   # delay per 30 s window: must not grow
                st["windows"].append({"at": now, "fps": round(len(st["recent"]) / 5, 1),
                                      "delayMs": round(sum(st["delays"]) / len(st["delays"]))})
        if cam_id in org["live"].get("streaming", []):
            last_watched = time.time()
        elif time.time() - last_watched > 10:
            return ok(None, "Nobody is watching")
    return ok(None, "Stream closed")


@app.post(f"{API}/edge/cameras/{{cam_id}}/frame")
async def edge_frame(cam_id: str, request: Request):
    (ctx, e) = edge_auth(request)
    if e is not None:
        return e
    body = await request.body()
    st = live_stats.setdefault(cam_id, {"frames": 0, "bytes": 0, "recent": [], "delays": [], "windows": []})
    now = time.time()
    st["frames"] += 1
    st["recent"] = [x for x in st["recent"] if now - x < 5] + [now]
    st["delays"] = (st["delays"] + [now * 1000 - int(request.headers.get("x-capture-time") or now * 1000)])[-150:]
    return ok({"bytes": len(body)})


@app.get("/mock/edge/live-stats")
def mock_live_stats():
    out = {}
    for cid, st in live_stats.items():
        d = st["delays"] or [0]
        out[cid] = {"frames": st["frames"], "fps": round(len(st["recent"]) / 5, 1),
                    "delayMsAvg": round(sum(d) / len(d)), "delayMsMax": round(max(d)),
                    "kbPerFrame": round(st["bytes"] / max(st["frames"], 1) / 1024, 1),
                    "windows": [{k: w[k] for k in ("fps", "delayMs")} for w in st.get("windows", [])]}
    return out


@app.put("/mock/orgs/{org_id}/config")
async def mock_set_config(org_id: str, request: Request):
    org = orgs.get(org_id)
    if org is None:
        return err(404, "no such org")
    org["config"] = {**org["config"], **(await request.json())}
    return ok(org_config(org))


@app.post("/mock/live/{org_id}")
async def mock_live(org_id: str, request: Request):
    """{"cameras": [...], "frameSeconds": 5} = old protocol;  {"streaming": [...], "stream": {...}} = v2."""
    org = orgs.get(org_id)
    if org is None:
        return err(404, "no such org")
    body = await request.json()
    org["live"] = body if "streaming" in body else {"frameSeconds": 5, **body}
    return ok(org["live"])


@app.post("/mock/edge/fail")
def mock_edge_fail(status: int = 503, count: int = 1):
    edge_fail.update(status=status, count=count)
    return edge_fail


@app.get("/mock/edge/state")
def mock_edge_state():
    return {"incidents": edge_log["incidents"][-200:], "rejected": edge_log["rejected"][-50:],
            "previews": edge_log["previews"], "heartbeats": edge_log["heartbeats"][-3:],
            "configGets": edge_log["configGets"], "accepted": len(edge_seen)}
