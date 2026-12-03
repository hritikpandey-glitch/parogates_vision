"""Is this person using a phone?" classifier (YOLO11s-cls, TensorRT), trained on Open Images person crops
(scripts/build_phone_dataset.py, scripts/train_phone_cls.py). It looks at the whole person, so it still works
when the wrists are hidden behind a desk or the phone is half covered by a hand, which the pose check can't see.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class PhoneClassifier:
    def __init__(self, path: Path, imgsz: int = 224):
        from ultralytics import YOLO
        self.imgsz = imgsz
        self.model = YOLO(str(path), task="classify")
        self.lock = threading.Lock()
        warm = self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)[0]
        names = {v: k for k, v in warm.names.items()}
        self.phone_idx = names["phone"]
        log.info("phone-use classifier loaded", extra={"model": str(path)})

    def prob(self, crop: np.ndarray) -> float:
        """Probability that the person in the crop is using a phone."""
        with self.lock:
            r = self.model.predict(crop, imgsz=self.imgsz, verbose=False)[0]
        return float(r.probs.data[self.phone_idx])
