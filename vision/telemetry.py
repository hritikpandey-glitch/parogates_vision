"""Device telemetry from sysfs (works without root and without jtop)."""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

import psutil

_GPU_LOAD_PATHS = ["/sys/devices/platform/gpu.0/load", "/sys/devices/platform/bus@0/17000000.gpu/load",
                   "/sys/devices/gpu.0/load"]


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read().strip()
    except Exception:  # some thermal zones (cv0..cv2) fail with EAGAIN when powered down
        return None


@lru_cache
def jetpack_version() -> str:
    try:
        out = subprocess.run(["dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        if out:
            return out.split("+")[0].split("-")[0]
    except Exception:
        pass
    rel = _read("/etc/nv_tegra_release") or ""
    m = re.search(r"R(\d+).*REVISION: ([\d.]+)", rel)
    if not m:
        return "unknown"
    l4t = f"{m.group(1)}.{m.group(2)}"
    known = {"36.3": "6.0", "36.4": "6.1"}
    major_minor = ".".join(l4t.split(".")[:2])
    jp = known.get(major_minor, "")
    if l4t.startswith("36.4.") and int(l4t.split(".")[2]) >= 3:
        jp = "6.2"
    return f"{jp} (L4T {l4t})" if jp else f"L4T {l4t}"


_power_cache: tuple[float, str] = (0.0, "unknown")


def power_mode() -> str:
    global _power_cache
    if time.time() - _power_cache[0] < 60:
        return _power_cache[1]
    mode = "unknown"
    try:
        out = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"NV Power Mode:\s*(\S+)", out)
        if m:
            mode = m.group(1)
    except Exception:
        pass
    _power_cache = (time.time(), mode)
    return mode


def gpu_pct() -> float | None:
    for p in _GPU_LOAD_PATHS:
        v = _read(p)
        if v is not None:
            return round(int(v) / 10.0, 1)
    return None


def temp_c() -> float | None:
    """Hottest readable thermal zone (tj = junction temperature when available)."""
    best = None
    for zone in glob.glob("/sys/devices/virtual/thermal/thermal_zone*"):
        v = _read(os.path.join(zone, "temp"))
        if v and v.lstrip("-").isdigit():
            t = int(v) / 1000.0
            if -40 < t < 150:
                best = t if best is None else max(best, t)
    return round(best, 1) if best is not None else None


class GpuSampler:
    """GPU load fluctuates per-sample; average it over a short window in a background thread."""

    def __init__(self, period: float = 0.2, window: int = 25):
        self.samples: list[float] = []
        self.window = window
        self.period = period
        self._t = threading.Thread(target=self._run, daemon=True, name="gpu-sampler")
        self._t.start()

    def _run(self):
        while True:
            v = gpu_pct()
            if v is not None:
                self.samples.append(v)
                del self.samples[:-self.window]
            time.sleep(self.period)

    def value(self) -> float | None:
        return round(sum(self.samples) / len(self.samples), 1) if self.samples else None


_sampler: GpuSampler | None = None


def sampler() -> GpuSampler:
    global _sampler
    if _sampler is None:
        _sampler = GpuSampler()
    return _sampler


def snapshot() -> dict:
    vm = psutil.virtual_memory()
    return {
        "jetpack": jetpack_version(),
        "gpuPct": sampler().value(),
        "cpuPct": psutil.cpu_percent(interval=None),
        "ramUsedMb": int((vm.total - vm.available) / 1024 / 1024),
        "tempC": temp_c(),
        "powerMode": power_mode(),
    }


def process_rss_mb() -> int:
    return int(psutil.Process().memory_info().rss / 1024 / 1024)


def disk_free_gb(path: Path) -> float:
    return round(shutil.disk_usage(path).free / 1e9, 1)
