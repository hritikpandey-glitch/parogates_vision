"""Service entry point:  python -m vision.main"""
from __future__ import annotations

import logging
import os
import signal
from contextlib import asynccontextmanager
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import telemetry
from .admin_auth import AdminAuth
from .api import build_router, health_payload, install_error_handlers
from .catalog import CatalogClient
from .config import PROJECT_DIR, VERSION, get_settings
from .detector import Detector
from .embedder import Embedder
from .engine.config_sync import ConfigSync
from .engine.core import Engine
from .engine.edge import EdgeClient
from .engine.health import CloudReporter, DeviceMonitor
from .engine.live import LiveManager
from .engine.spool import Spool
from .engine.uploader import Uploader
from .gallery import GalleryBuilder, GalleryManager
from .jobs import JobManager
from .licensing import LicenseManager
from .logutil import setup_logging
from .monitor import EventLog, HistorySampler
from .pipeline import Services
from .reporter import ReporterManager
from .setup_api import build_engine_router, build_setup_router
from .ui_api import build_ui_router

log = logging.getLogger("vision")

UI_DIST = PROJECT_DIR / "frontend" / "dist"


def create_services(settings):
    det_path, emb_path = settings.detector_path(), settings.embedder_path()
    if not emb_path.exists():
        raise SystemExit(f"embedder engine missing: {emb_path}. Run scripts/export_engines.py first.")
    detector = Detector(det_path, settings.detector_imgsz)
    embedder = Embedder(emb_path, settings.color_weight)
    gallery = GalleryManager(settings, CatalogClient(settings), GalleryBuilder(settings, detector, embedder))
    return Services(settings, detector, embedder, gallery), {"detector": det_path.name, "embedder": emb_path.name}


def create_app() -> FastAPI:
    s = get_settings()
    setup_logging(s.path("logs"), s.log_level)
    telemetry.sampler()
    log.info("starting", extra={"version": VERSION, "deviceId": s.vision_device_id, "backend": s.backend_base,
                                "dataDir": str(s.data_dir)})
    os.chmod(s.data_dir, 0o700)   # licence, config cache, spool and (later) face gallery: owner only
    licence = LicenseManager(s)
    if (licence.record or {}).get("cloudUrl"):
        s.cloud_url = licence.record["cloudUrl"]  # the activated cloud wins over .env
    svc, models = create_services(s)
    svc.licensed_events = licence.licensed_events
    reporters = ReporterManager(s)
    jobs = JobManager(svc, reporters, licence=licence)
    events = EventLog()
    svc.on_event = events.record

    # event engine: /edge/config -> cameras + events -> spool -> /edge/incidents
    engine_dir = s.path("engine")
    edge = EdgeClient(s, licence)
    spool = Spool(engine_dir)
    engine = Engine(s, licence, svc.detector, spool, max_fps=s.engine_max_fps)
    config_sync = ConfigSync(edge, licence, engine_dir, on_change=engine.apply)
    engine.raw = config_sync.raw          # start from the cache after a reboot
    engine.device_monitor = DeviceMonitor(s, edge, spool)
    uploader = Uploader(edge, spool, licence, config_sync.upload)
    cloud = CloudReporter(s, licence, edge, engine, config_sync)
    engine.edge = edge
    from .engine.face_gallery import FaceGallery
    engine.face_gallery = FaceGallery(s.data_dir, edge, licence)   # employee faces (models load at engine start)
    from .engine.person_registry import PersonRegistry
    engine.person_registry = PersonRegistry(s.data_dir, edge, licence, enabled=s.auto_person_ids)
    if s.anthropic_api_key:
        from .engine.claude_vision import ClaudeVision
        engine.claude = ClaudeVision(s.anthropic_api_key, s.claude_model)
        log.info("Claude second opinion on", extra={"model": s.claude_model, "verify": s.claude_verify,
                                                     "auditSeconds": s.claude_audit_seconds})
    from .engine import live as live_mod
    live_mod.OVERRIDES.update({k: v for k, v in (("maxWidth", s.live_max_width), ("jpegQuality", s.live_jpeg_quality))
                               if v})
    live = LiveManager(licence, edge, engine, cloud)

    def on_invalid(reason: str):
        jobs.stop_all(reason)
        engine.suspend(reason)
    licence.on_invalid = on_invalid

    state = SimpleNamespace(settings=s, gallery=svc.gallery, jobs=jobs, reporters=reporters, models=models,
                            licence=licence, history=HistorySampler(s, jobs), events=events, engine=engine,
                            config_sync=config_sync, uploader=uploader, cloud=cloud, edge=edge, live=live,
                            admin=AdminAuth(s.data_dir))

    @asynccontextmanager
    async def lifespan(_app):
        reporters.resume_orphans()
        svc.gallery.start()
        licence.start()
        if s.engine_enabled:
            engine.start()
            config_sync.start()
            uploader.enabled.set()
            uploader.start()
            cloud.start()
            live.start()
        log.info("ready", extra={"port": s.http_port, "ramMb": telemetry.process_rss_mb()})
        yield
        log.info("shutting down: stopping jobs and flushing spools")
        svc.gallery.stop()
        jobs.shutdown(timeout=15)
        log.info("shutdown complete")

    app = FastAPI(title="Parogates Vision Node", version=VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    install_error_handlers(app)
    app.include_router(build_router(state))
    app.include_router(build_ui_router(state))
    app.include_router(build_setup_router(state))
    app.include_router(build_engine_router(state, health_payload))
    if UI_DIST.is_dir():  # built React UI (frontend/); mounted last so the API routes above win
        app.mount("/", StaticFiles(directory=UI_DIST, html=True), name="ui")
    app.state.vision = state
    return app


def main():
    s = get_settings()
    app = create_app()
    config = uvicorn.Config(app, host=s.http_host, port=s.http_port, log_config=None, access_log=False,
                            timeout_graceful_shutdown=20)
    server = uvicorn.Server(config)
    signal.signal(signal.SIGTERM, lambda *_: setattr(server, "should_exit", True))
    server.run()


if __name__ == "__main__":
    main()
