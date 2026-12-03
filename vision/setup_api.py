"""Licence setup: GET /setup (static page) and its JSON actions. No device key: it is how a device gets licensed.
Answers only clients on the local network (loopback, private and link-local addresses). Everything except the
page itself, the logo and the password / login calls needs the local admin password (admin_auth.py).

Also here: GET /health (LAN) and GET /engine/cameras/{id}/frame.jpg (admin) for on-site troubleshooting."""
from __future__ import annotations

import ipaddress
from pathlib import Path

import cv2
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response

from .admin_auth import COOKIE, SESSION_SEC
from .engine.streams import mask_url
from .licensing import MAX_ACTIVATION_BYTES, ActivationFileError, CloudError

SETUP_HTML = Path(__file__).resolve().parent / "static" / "setup.html"


def local_network_only(request: Request):
    host = request.client.host if request.client else ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is None or not (ip.is_loopback or ip.is_private or ip.is_link_local):
        raise HTTPException(status_code=403, detail="Setup is only available on the local network")


def cloud_error_response(e: CloudError) -> JSONResponse:
    status = e.status if 400 <= e.status < 600 else 502
    body = {"message": e.message}
    if e.errors:
        body["errors"] = e.errors
    return JSONResponse(status_code=status, content=body)


def cameras_view(state) -> dict:
    """Read-only camera list for /setup: what the cloud configured and how each camera runs here."""
    raw = state.config_sync.raw or {}
    run = {c["id"]: c for c in state.engine.health()["cameras"]}
    cams = []
    for c in raw.get("cameras") or []:
        r = run.get(c["id"], {})
        cams.append({"id": c["id"], "name": c.get("name"), "project": c.get("project"), "location": c.get("location"),
                     "floor": c.get("floor"), "position": c.get("position"), "url": mask_url(c.get("streamUrl") or ""),
                     "frameRate": c.get("frameRate"), "status": r.get("status", "not running"),
                     "message": r.get("message"), "fps": r.get("fps"),
                     "events": [{"code": e.get("code"), "name": e.get("name"),
                                 "running": e.get("code") in (r.get("events") or [])} for e in c.get("events") or []]})
    return {"config": state.config_sync.health(), "engine": {"running": state.engine.running,
                                                             "suspendedReason": state.engine.suspended_reason},
            "cameras": cams, "unsupportedEvents": state.engine.unsupported()}


def build_setup_router(state) -> APIRouter:
    lic = state.licence
    auth = state.admin
    admin = Depends(auth.require)
    r = APIRouter(prefix="/setup", dependencies=[Depends(local_network_only)])

    @r.get("")
    def page():
        return FileResponse(SETUP_HTML, media_type="text/html", headers={"Cache-Control": "no-store"})

    # --- admin password -----------------------------------------------------------------------------
    @r.get("/auth")
    def auth_state(request: Request):
        return {"passwordSet": auth.password_set, "loggedIn": auth.logged_in(request)}

    def _login_response(body: dict) -> JSONResponse:
        resp = JSONResponse(body)
        resp.set_cookie(COOKIE, auth.new_session(), max_age=SESSION_SEC, httponly=True, samesite="strict", path="/")
        return resp

    @r.post("/auth/password")
    def set_password(request: Request, password: str = Body(..., embed=True)):
        if auth.password_set and not auth.logged_in(request):
            raise HTTPException(status_code=401, detail="Log in to change the admin password.")
        try:
            auth.set_password(password)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return _login_response({"passwordSet": True, "loggedIn": True})

    @r.post("/auth/login")
    def login(password: str = Body(..., embed=True)):
        if not auth.password_set:
            raise HTTPException(status_code=400, detail="No admin password yet: set one first.")
        if not auth.check(password):
            raise HTTPException(status_code=401, detail="Wrong password.")
        return _login_response({"passwordSet": True, "loggedIn": True})

    @r.post("/auth/logout")
    def admin_logout(request: Request):
        auth.end_session(request.cookies.get(COOKIE))
        resp = JSONResponse({"loggedIn": False})
        resp.delete_cookie(COOKIE, path="/")
        return resp

    # --- licence ------------------------------------------------------------------------------------------
    @r.get("/license", dependencies=[admin])
    def license_view():
        return lic.view()

    @r.post("/activate", dependencies=[admin])
    async def activate(file: UploadFile = File(...), cloudUrl: str = Form("")):
        raw = await file.read(MAX_ACTIVATION_BYTES + 1)
        try:
            view = await run_in_threadpool(lic.activate, cloudUrl or None, raw)  # blocking cloud calls
        except ActivationFileError as e:
            return JSONResponse(status_code=400, content={"message": str(e)})
        except CloudError as e:
            return cloud_error_response(e)
        state.config_sync.trigger()   # fetch this company's cameras straight away
        return view

    @r.post("/verify", dependencies=[admin])
    def verify():
        outcome = lic.verify_now()
        if outcome == "ok":
            state.config_sync.trigger()
        return {"outcome": outcome, **lic.view()}

    @r.post("/logout", dependencies=[admin])
    def logout():
        state.engine.suspend("Licence removed from this device")
        state.engine.raw = None
        state.config_sync.forget()   # the cameras belonged to the old company
        if getattr(state.engine, "face_gallery", None) is not None:
            state.engine.face_gallery.wipe()   # and so did the employees' photos and face prints
        if getattr(state.engine, "person_registry", None) is not None:
            state.engine.person_registry.wipe()
        return lic.logout()

    @r.get("/logo")
    def logo():
        p = lic.logo_path()
        if p is None:
            raise HTTPException(status_code=404, detail="no logo")
        return FileResponse(p, headers={"Cache-Control": "no-cache"})

    # --- cameras (read-only: cameras and events are changed only in the portal) -----------------------
    @r.get("/cameras", dependencies=[admin])
    def cameras():
        return cameras_view(state)

    @r.post("/config/refresh", dependencies=[admin])
    async def refresh():
        if not lic.is_valid():
            raise HTTPException(status_code=409, detail="The device has no valid licence.")
        changed = await run_in_threadpool(state.config_sync.poll)
        body = cameras_view(state)
        if body["config"]["lastError"]:
            return JSONResponse(status_code=502, content={"message": body["config"]["lastError"], **body})
        return {"changed": changed, **body}

    return r


def build_engine_router(state, health_payload) -> APIRouter:
    r = APIRouter(dependencies=[Depends(local_network_only)])

    @r.get("/health")
    def health():
        return health_payload(state)

    @r.get("/engine/cameras/{camera_id}/frame.jpg", dependencies=[Depends(state.admin.require)])
    def frame(camera_id: str):
        img = state.engine.latest_frame(camera_id)
        if img is None:
            raise HTTPException(status_code=404, detail="No frame from this camera yet")
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    return r
