"""Face detection (SCRFD), alignment, quality checks, face prints (ArcFace) and body prints (OSNet re-ID).

* SCRFD-10G (InsightFace buffalo_l `det_10g`): boxes + 5 landmarks (eyes, nose, mouth corners).
* Alignment: similarity transform of the 5 landmarks onto the standard 112x112 ArcFace template.
* ArcFace R50 (InsightFace buffalo_l `w600k_r50`): 512-d face print, L2-normalised.
* OSNet-x0.25 (MSMT17): 512-d body appearance print, used only to keep an identity through a lost track.
All three run as TensorRT FP16 engines built by scripts/build_face_models.py.
"""
from __future__ import annotations

import logging
import math
import threading
from pathlib import Path

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)

SCRFD_ENGINE, ARCFACE_ENGINE, OSNET_ENGINE = "scrfd_10g.engine", "arcface_r50.engine", "osnet_x0_25.engine"
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                             [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
DET_THRESH = 0.5
NMS_THRESH = 0.4
NOSE_DEPTH = 0.85      # nose-tip depth / half the eye distance (average adult): turns the nose offset into yaw

# photo checks (enrolment)
PHOTO_MIN_FACE = 80
PHOTO_OTHER_FACE = 40
PHOTO_MIN_SHARP = 60.0
PHOTO_MAX_YAW = 45.0


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (rotation + uniform scale + translation), Umeyama. Returns a 2x3 matrix."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / n
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    r = u @ np.diag(d) @ vt
    var_s = (s0 ** 2).sum() / n
    scale = (sig * d).sum() / max(var_s, 1e-12)
    t = mu_d - scale * r @ mu_s
    return np.hstack([scale * r, t[:, None]]).astype(np.float32)


def align(img: np.ndarray, kps: np.ndarray) -> np.ndarray:
    m = similarity_transform(kps, ARCFACE_TEMPLATE)
    return cv2.warpAffine(img, m, (112, 112), borderValue=0)


def yaw_deg(kps: np.ndarray) -> float:
    """Head yaw from the landmarks: how far the nose tip sits off the face's mid-line, relative to half the eye
    distance (both shrink / grow together as the head turns). 0 = frontal, ~45 = half profile."""
    le, re, nose, lm, rm = np.asarray(kps, np.float32)
    mid = (le[0] + re[0] + lm[0] + rm[0]) / 4.0
    half = max(abs(re[0] - le[0]) / 2.0, 1e-3)
    return abs(math.degrees(math.atan((nose[0] - mid) / half / NOSE_DEPTH)))


def sharpness(aligned: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def decode_scrfd(outs: list[np.ndarray], size: int, thresh: float = DET_THRESH):
    """SCRFD heads (3 strides x score / box / landmarks, 2 anchors per cell) -> boxes [N,4], scores [N],
    landmarks [N,5,2] in input pixels."""
    groups = {1: [], 4: [], 10: []}
    for o in outs:
        o = o.reshape(-1, o.shape[-1])
        groups[o.shape[-1]].append(o)
    for k in groups:
        groups[k].sort(key=lambda a: -a.shape[0])   # stride 8 has the most anchors
    boxes, scores, kpss = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        sc, bb, kp = groups[1][i][:, 0], groups[4][i] * stride, groups[10][i] * stride
        g = size // stride
        ys, xs = np.mgrid[:g, :g]
        centres = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * stride
        centres = np.repeat(centres, 2, axis=0)
        keep = sc >= thresh
        if not keep.any():
            continue
        c, bb, kp = centres[keep], bb[keep], kp[keep].reshape(-1, 5, 2)
        boxes.append(np.stack([c[:, 0] - bb[:, 0], c[:, 1] - bb[:, 1], c[:, 0] + bb[:, 2], c[:, 1] + bb[:, 3]], -1))
        kpss.append(kp + c[:, None, :])
        scores.append(sc[keep])
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros((0, 5, 2), np.float32)
    boxes, scores, kpss = np.concatenate(boxes), np.concatenate(scores), np.concatenate(kpss)
    keep = _nms(boxes, scores, NMS_THRESH)
    return boxes[keep], scores[keep], kpss[keep]


class FaceModels:
    """Thread-safe facade over the three engines."""

    def __init__(self, directory: Path):
        from .trt_runner import TrtRunner
        self.scrfd = TrtRunner(directory / SCRFD_ENGINE)
        self.arcface = TrtRunner(directory / ARCFACE_ENGINE)
        self.osnet = TrtRunner(directory / OSNET_ENGINE) if (directory / OSNET_ENGINE).exists() else None
        lo, hi = self.scrfd.min_shape[2], self.scrfd.max_shape[2]
        self.det_small = 320 if lo <= 320 <= hi else hi    # person crops are small: 320 is enough and faster
        self.det_large = hi
        self.lock = threading.Lock()
        self.timing = {"detMs": 0.0, "embedMs": 0.0, "bodyMs": 0.0}
        log.info("face models loaded", extra={"detSizes": [self.det_small, self.det_large],
                                              "reid": self.osnet is not None})

    @staticmethod
    def available(directory: Path) -> bool:
        return (directory / SCRFD_ENGINE).exists() and (directory / ARCFACE_ENGINE).exists()

    # --- detection ------------------------------------------------------------------------------------
    @torch.no_grad()
    def detect(self, img: np.ndarray, size: int | None = None, thresh: float = DET_THRESH):
        """Faces in a BGR image: (boxes [N,4], scores [N], landmarks [N,5,2]) in image pixels."""
        import time
        size = size or self.det_large
        t0 = time.monotonic()
        h, w = img.shape[:2]
        s = size / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x = torch.from_numpy(canvas).cuda()[..., [2, 1, 0]].permute(2, 0, 1)[None].float()
        x = (x - 127.5) / 128.0
        boxes, scores, kps = decode_scrfd(self.scrfd(x), size, thresh)
        self.timing["detMs"] = (time.monotonic() - t0) * 1000
        return boxes / s, scores, kps / s

    # --- face prints ----------------------------------------------------------------------------------
    @torch.no_grad()
    def embed(self, aligned: list[np.ndarray]) -> np.ndarray:
        """Aligned 112x112 BGR faces -> [N,512] L2-normalised."""
        import time
        if not aligned:
            return np.zeros((0, 512), np.float32)
        t0 = time.monotonic()
        out = []
        for i in range(0, len(aligned), self.arcface.max_batch):
            b = np.stack(aligned[i:i + self.arcface.max_batch])
            x = torch.from_numpy(b).cuda()[..., [2, 1, 0]].permute(0, 3, 1, 2).float()
            out.append(self.arcface((x - 127.5) / 127.5)[0])
        self.timing["embedMs"] = (time.monotonic() - t0) * 1000
        return l2n(np.concatenate(out).astype(np.float32))

    # --- body prints ----------------------------------------------------------------------------------
    _MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    _STD = np.array([0.229, 0.224, 0.225], np.float32)

    @torch.no_grad()
    def body(self, crops: list[np.ndarray]) -> np.ndarray:
        """Person crops (BGR) -> [N,512] L2-normalised appearance prints (OSNet re-ID, 256x128)."""
        import time
        if self.osnet is None or not crops:
            return np.zeros((0, 512), np.float32)
        t0 = time.monotonic()
        out = []
        for i in range(0, len(crops), self.osnet.max_batch):
            b = np.stack([cv2.resize(c, (128, 256), interpolation=cv2.INTER_LINEAR)
                          for c in crops[i:i + self.osnet.max_batch]])
            x = torch.from_numpy(b).cuda()[..., [2, 1, 0]].float().div_(255.0)
            x = ((x - torch.from_numpy(self._MEAN).cuda()) / torch.from_numpy(self._STD).cuda()).permute(0, 3, 1, 2)
            out.append(self.osnet(x)[0])
        self.timing["bodyMs"] = (time.monotonic() - t0) * 1000
        return l2n(np.concatenate(out).astype(np.float32))

    # --- enrolment photo ------------------------------------------------------------------------------
    def photo_print(self, img: np.ndarray) -> tuple[np.ndarray | None, str | None, dict]:
        """One enrolment photo -> (embedding, None, info) or (None, reason, info)."""
        boxes, scores, kps = self.detect(img, self.det_large)
        if len(boxes) == 0:
            return None, "no face found", {}
        heights = boxes[:, 3] - boxes[:, 1]
        if int((heights > PHOTO_OTHER_FACE).sum()) > 1:
            return None, "more than one face", {"faces": int((heights > PHOTO_OTHER_FACE).sum())}
        i = int(heights.argmax())
        info = {"facePx": int(heights[i]), "score": round(float(scores[i]), 3)}
        if heights[i] < PHOTO_MIN_FACE:
            return None, "face too small", info
        face = align(img, kps[i])
        info["sharpness"] = round(sharpness(face), 1)
        info["yaw"] = round(yaw_deg(kps[i]), 1)
        if info["sharpness"] < PHOTO_MIN_SHARP:
            return None, "face too blurry", info
        if info["yaw"] > PHOTO_MAX_YAW:
            return None, "face turned away", info
        return self.embed([face])[0], None, info
