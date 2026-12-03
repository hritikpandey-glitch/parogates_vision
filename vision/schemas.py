"""Request bodies of the device API (contract section 3.2)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _M(BaseModel):
    model_config = ConfigDict(extra="ignore")


class SourceSpec(_M):
    type: Literal["rtsp", "file", "youtube", "http"]
    url: str = Field(min_length=1)
    cameraId: Optional[int] = None

    @model_validator(mode="after")
    def _check_url(self):
        u = self.url.strip()
        if self.type == "rtsp" and not u.lower().startswith(("rtsp://", "rtsps://")):
            raise ValueError("rtsp source url must start with rtsp://")
        if self.type in ("youtube", "http") and not u.lower().startswith(("http://", "https://")):
            raise ValueError(f"{self.type} source url must start with http:// or https://")
        if self.type == "file" and not (u.startswith("/") or u.lower().startswith(("http://", "https://"))):
            raise ValueError("file source url must be a backend path (/uploads/...) or an http(s) URL")
        return self


class DetectorSettings(_M):
    confidence: float = Field(0.35, ge=0.01, le=0.99)
    iou: float = Field(0.5, ge=0.05, le=0.95)
    classes: Optional[list[str]] = None


class RecognitionSettings(_M):
    acceptThreshold: float = Field(0.72, ge=0.0, le=1.0)
    minVotes: int = Field(3, ge=1, le=50)
    maxVotes: int = Field(8, ge=1, le=50)

    @model_validator(mode="after")
    def _votes(self):
        if self.maxVotes < self.minVotes:
            raise ValueError("maxVotes must be >= minVotes")
        return self


class LineSpec(_M):
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _nonzero(self):
        if abs(self.x1 - self.x2) < 1e-6 and abs(self.y1 - self.y2) < 1e-6:
            raise ValueError("line endpoints must differ")
        return self


class CountingSettings(_M):
    mode: Literal["line", "track"] = "line"
    line: Optional[LineSpec] = None
    direction: Literal["any", "positive", "negative"] = "any"

    @model_validator(mode="after")
    def _line_required(self):
        if self.mode == "line" and self.line is None:
            raise ValueError("counting.line is required when mode is 'line'")
        return self


class JobSettings(_M):
    detector: DetectorSettings = DetectorSettings()
    recognition: RecognitionSettings = RecognitionSettings()
    counting: CountingSettings = CountingSettings(mode="track")
    maxFps: Optional[float] = Field(None, gt=0, le=120)
    snapshots: bool = True
    preview: bool = True


class JobRequest(_M):
    jobId: str = Field(min_length=1, max_length=64)
    source: SourceSpec
    settings: JobSettings = JobSettings()
    callbackUrl: Optional[str] = None

    @field_validator("jobId")
    @classmethod
    def _job_id(cls, v: str):
        if not all(c.isalnum() or c in "-_." for c in v):
            raise ValueError("jobId may contain only letters, digits, '-', '_' and '.'")
        return v

    @field_validator("callbackUrl")
    @classmethod
    def _cb(cls, v):
        if v is not None and not v.lower().startswith(("http://", "https://")):
            raise ValueError("callbackUrl must be an http(s) URL")
        return v
