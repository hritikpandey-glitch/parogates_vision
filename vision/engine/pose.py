"""Small pose model (YOLO11n-pose, TensorRT) used to tell whether a detected phone is in someone's hand.

Run only on a person crop in which the detector already found a phone, so it costs nothing while no phone is
around. COCO keypoints: 0 nose, 3/4 ears, 9/10 wrists.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

NOSE, L_EAR, R_EAR, L_WRIST, R_WRIST = 0, 3, 4, 9, 10
KP_CONF = 0.3
HAND_FRAC = 0.07   # a hand's length, as a fraction of the person crop height


class PoseModel:
    def __init__(self, path: Path, imgsz: int = 320):
        from ultralytics import YOLO
        self.imgsz = imgsz
        self.model = YOLO(str(path), task="pose")
        self.lock = threading.Lock()
        self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, verbose=False)   # warm-up
        log.info("pose model loaded", extra={"model": str(path)})

    def main_person(self, crop: np.ndarray) -> np.ndarray | None:
        """Keypoints (17, 3: x, y, conf) in crop pixels of the largest person in the crop, or None."""
        with self.lock:
            r = self.model.predict(crop, imgsz=self.imgsz, conf=0.25, verbose=False)[0]
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None
        b = r.boxes.xyxy.cpu().numpy()
        i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
        return r.keypoints.data[i].cpu().numpy()

NEAR_KP_CONF = 0.5   # a 'near hand' wrist must be clearly seen (not guessed behind the back)
CALL_HAND_FRAC = 0.18   # a call: the holding wrist below the phone at the ear


def _dist_to_box(px: float, py: float, box) -> float:
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return (dx * dx + dy * dy) ** 0.5


def phone_touched(kp: np.ndarray, phone_box, person_h: float) -> tuple[bool, str]:
    """(touched, how):
    * "hand": a wrist on the phone (within half its size): it is held;
    * "call": the phone at an ear with a wrist holding it there;
    * "near hand": a clearly seen wrist within a hand's length (the phone in the palm / fingers, or a hand
      resting beside a phone on the desk). The caller counts it only if the phone also moved since its last
      check: a phone in use moves, one lying on the desk or in a lap doesn't."""
    diag = ((phone_box[2] - phone_box[0]) ** 2 + (phone_box[3] - phone_box[1]) ** 2) ** 0.5
    contact = max(0.02 * person_h, 0.5 * diag)
    reach = max(HAND_FRAC * person_h, 0.8 * diag)
    wrists = [kp[i] for i in (L_WRIST, R_WRIST) if kp[i][2] >= KP_CONF]
    nose = kp[NOSE]
    if nose[2] >= KP_CONF:   # something covering the eyes / nose is glasses or a hand at the face, not a phone
        if _dist_to_box(nose[0], nose[1], phone_box) <= 0.2 * diag:
            return False, "at the eyes (glasses?)"
    if any(_dist_to_box(w[0], w[1], phone_box) <= contact for w in wrists):
        return True, "hand"
    face = [kp[i] for i in (L_EAR, R_EAR) if kp[i][2] >= KP_CONF]   # a call: the phone at an ear, held there
    for f in face:
        if _dist_to_box(f[0], f[1], phone_box) <= 0.12 * person_h and \
                any(_dist_to_box(w[0], w[1], phone_box) <= CALL_HAND_FRAC * person_h for w in wrists):
            return True, "call"
    if any(w[2] >= NEAR_KP_CONF and _dist_to_box(w[0], w[1], phone_box) <= reach for w in wrists):
        return True, "near hand"
    return False, "not in hand"
