"""Parogates Vision Node."""
import os

# Thread pools must be capped before torch / OpenCV are imported. With the defaults, OpenMP worker threads
# spin-wait on all 6 cores; capped, the same video runs faster (48 vs 40 FPS) with 65 % less CPU time,
# which leaves headroom for the second concurrent job and the GStreamer decoders.
for _k, _v in {"OMP_NUM_THREADS": "2", "OMP_WAIT_POLICY": "PASSIVE", "OPENCV_NUM_THREADS": "2"}.items():
    os.environ.setdefault(_k, _v)

# Ultralytics writes its settings file under $HOME by default (internal eMMC); keep it on the SSD.
os.environ.setdefault("YOLO_CONFIG_DIR", "/mnt/ssd/parogates-vision/data/cache/ultralytics")
