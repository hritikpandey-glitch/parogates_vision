"""Service configuration, loaded from environment variables and `.env`."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_DIR = Path(__file__).resolve().parent.parent
VERSION = "2.0.0"


class Settings(BaseSettings):
    # .env (in git) then .env.secrets (not in git: API keys); the later file wins
    model_config = SettingsConfigDict(env_file=(str(PROJECT_DIR / ".env"), str(PROJECT_DIR / ".env.secrets")),
                                      extra="ignore")

    # --- identity / backend contract -------------------------------------------------
    vision_device_id: str = "jetson-orin-01"
    vision_device_key: str = "change-me"
    backend_url: str = "http://127.0.0.1:5050"   # legacy name of CLOUD_URL
    cloud_url: str = ""                     # Parogates cloud; activation can also supply it
    api_prefix: str = "/api/v1"
    http_host: str = "0.0.0.0"
    http_port: int = 8090
    data_dir: Path = Path("/mnt/ssd/parogates-vision/data")
    catalog_poll_seconds: int = 60

    # --- models ----------------------------------------------------------------------
    detector_model: str = "yolo11s"          # base name; <data>/models/<name>.engine (or .pt fallback)
    detector_imgsz: int = 640
    embedder_model: str = "dinov2_vits14"    # <data>/models/<name>.engine
    embed_batch_max: int = 16
    color_weight: float = 0.4               # share of the colour histogram in the similarity (0 = DINOv2 only)

    # --- jobs ------------------------------------------------------------------------
    max_concurrent_jobs: int = 2
    track_buffer_frames: int = 30           # frames a lost track is kept before it is closed
    track_min_frames: int = 5               # `track` counting mode: minimum track life
    count_settle_frames: int = 12           # after a line crossing, wait at most this long for more votes
    default_accept_threshold: float = 0.72
    stats_interval_sec: float = 5.0

    # --- gallery building ------------------------------------------------------------
    render_size: int = 320
    render_azimuth_step: int = 15
    render_elevations: str = "-10,15,35"
    augment_images: bool = True
    gallery_crop_conf: float = 0.25

    # --- reporter --------------------------------------------------------------------
    report_interval_sec: float = 1.0
    report_batch_size: int = 20
    report_timeout_sec: float = 10.0

    # --- preview ---------------------------------------------------------------------
    preview_max_fps: float = 10.0
    preview_max_width: int = 960
    preview_jpeg_quality: int = 70

    # --- training data collection ----------------------------------------------------
    save_crops: bool = True
    crop_save_min_similarity: float = 0.85
    crop_save_max_per_product: int = 5000

    # --- alerts ----------------------------------------------------------------------
    overheat_c: float = 85.0
    disk_low_gb: float = 10.0
    alert_cooldown_sec: float = 300.0

    # --- local web UI ----------------------------------------------------------------
    ui_remote_access: bool = False          # false: /ui/api answers only requests from this machine
    ui_history_seconds: int = 1800
    ui_sample_sec: float = 2.0

    # --- event engine (cloud /edge API) -------------------------------------------------
    engine_enabled: bool = True
    engine_max_fps: float = 8.0             # per camera; also never above the camera's frameRate
    engine_use_substream: bool = True       # analyse Hikvision/Dahua substreams (false: main stream, e.g. for 30 fps live)
    engine_prefer_main_stream: bool = False # analyse the main stream even when the portal URL is a substream

    # --- Claude (Anthropic API) second opinion -----------------------------------------
    anthropic_api_key: str = ""             # empty: Claude is not used
    claude_model: str = "claude-opus-5-5"
    claude_verify: bool = True              # office alerts wait for Claude's confirmation before they are sent
    claude_audit_seconds: float = 60.0      # Claude checks each office camera this often (0 = off)
    collect_phone_training: bool = True     # save person crops labelled by Claude (phone / no phone) for retraining
    live_max_width: int = 0                 # live view width in px (0 = what the portal asks; 1920 = full HD)
    live_jpeg_quality: int = 0              # live view JPEG quality 1-100 (0 = what the portal asks)
    auto_person_ids: bool = True            # save every new face (not an employee) with a per_ ID for naming in the cloud

    # --- licensing -------------------------------------------------------------------
    verify_interval_hours: float = 12.0
    offline_grace_days: float = 7.0
    software_version: str = VERSION

    log_level: str = "INFO"

    # ---------------------------------------------------------------------------------
    @property
    def cloud_base(self) -> str:
        return (self.cloud_url or self.backend_url).rstrip("/")

    @property
    def backend_base(self) -> str:
        return self.cloud_base

    @property
    def catalog_url(self) -> str:
        return f"{self.backend_base}{self.api_prefix}/vision/catalog"

    @property
    def elevations(self) -> list[float]:
        return [float(x) for x in self.render_elevations.split(",") if x.strip()]

    def path(self, *parts: str) -> Path:
        p = self.data_dir.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        return self.path("models")

    def detector_path(self) -> Path:
        engine = self.models_dir / f"{self.detector_model}.engine"
        return engine if engine.exists() else self.models_dir / f"{self.detector_model}.pt"

    def embedder_path(self) -> Path:
        return self.models_dir / f"{self.embedder_model}.engine"


@lru_cache
def get_settings() -> Settings:
    return Settings()
