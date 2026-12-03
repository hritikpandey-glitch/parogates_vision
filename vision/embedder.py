"""DINOv2 image embedder running as a TensorRT engine (dynamic batch, FP16)."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

log = logging.getLogger(__name__)

INPUT_SIZE = 224
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_PAD_BGR = (104, 116, 124)  # ImageNet mean, so padding is "neutral" after normalisation


class TrtEmbedderEngine:
    """Thin TensorRT runner. I/O buffers are torch CUDA tensors, so no pycuda is needed."""

    def __init__(self, engine_path: Path):
        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.output_name = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.max_batch = self.engine.get_tensor_profile_shape(self.input_name, 0)[2][0]
        self.dim = self.engine.get_tensor_shape(self.output_name)[-1]
        self.stream = torch.cuda.Stream()

    def infer(self, x: torch.Tensor) -> torch.Tensor:
        """x: float32 CUDA tensor [B,3,224,224], already normalised. Returns [B,dim] float32."""
        outs = []
        for i in range(0, x.shape[0], self.max_batch):
            xb = x[i:i + self.max_batch].contiguous()
            out = torch.empty((xb.shape[0], self.dim), dtype=torch.float32, device="cuda")
            self.context.set_input_shape(self.input_name, tuple(xb.shape))
            self.context.set_tensor_address(self.input_name, xb.data_ptr())
            self.context.set_tensor_address(self.output_name, out.data_ptr())
            torch.cuda.current_stream().synchronize()
            self.context.execute_async_v3(self.stream.cuda_stream)
            self.stream.synchronize()
            outs.append(out)
        return torch.cat(outs)


def letterbox_square(img: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Pad a BGR crop to a square (keeps the label/shape un-distorted), then resize."""
    h, w = img.shape[:2]
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    sq = cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=_PAD_BGR)
    interp = cv2.INTER_AREA if s > size else cv2.INTER_LINEAR
    return cv2.resize(sq, (size, size), interpolation=interp)


COLOR_BINS = 16 * 3 + 4  # 16 hues x 3 saturation levels for coloured pixels + 4 grey levels


def color_descriptor(img: np.ndarray) -> np.ndarray:
    """Hellinger-normalised HSV histogram of the crop's central region (mostly product, little background).

    DINOv2 is trained with colour-jitter augmentation, so its embedding is largely colour-invariant: two
    bottles of the same shape but different colours look alike to it. For products colour is a primary cue,
    so this descriptor is fused into the embedding (cosine of the fused vector = weighted sum of both)."""
    h, w = img.shape[:2]
    c = img[int(h * 0.15):max(int(h * 0.85), 1), int(w * 0.2):max(int(w * 0.8), 1)]
    if max(c.shape[:2]) > 128:
        f = 128 / max(c.shape[:2])
        c = cv2.resize(c, (max(int(c.shape[1] * f), 1), max(int(c.shape[0] * f), 1)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    chromatic = (sat >= 50) & (val >= 40)
    hist = np.zeros(COLOR_BINS, np.float32)
    idx = (hue * 16 // 180) * 3 + np.clip((sat - 50) * 3 // 206, 0, 2)
    np.add.at(hist, idx[chromatic], 1)
    np.add.at(hist, 48 + np.clip(val[~chromatic] * 4 // 256, 0, 3), 1)
    hist = np.sqrt(hist / max(hist.sum(), 1.0))
    return hist / (np.linalg.norm(hist) + 1e-9)


class Embedder:
    """Thread-safe wrapper: BGR crops in, L2-normalised embeddings (CUDA tensor) out.

    The vector is [sqrt(1-w) * DINOv2, sqrt(w) * colour], so the cosine similarity of two vectors is
    (1-w) * cos(DINOv2) + w * cos(colour), and the gallery match stays a single matrix multiply."""

    def __init__(self, engine_path: Path, color_weight: float = 0.4):
        self.engine = TrtEmbedderEngine(engine_path)
        self.color_weight = float(color_weight)
        self.dim = self.engine.dim + (COLOR_BINS if self.color_weight > 0 else 0)
        self.descriptor_tag = f"dino{self.engine.dim}+color{self.color_weight:.2f}v1"
        self.lock = threading.Lock()
        self.mean = _MEAN.cuda()
        self.std = _STD.cuda()
        log.info("embedder loaded", extra={"engine": str(engine_path), "dim": self.dim,
                                           "colorWeight": self.color_weight,
                                           "max_batch": int(self.engine.max_batch)})

    @torch.no_grad()
    def embed(self, crops: list[np.ndarray]) -> torch.Tensor:
        if not crops:
            return torch.empty((0, self.dim), device="cuda")
        batch = np.stack([letterbox_square(c) for c in crops])  # B,H,W,3 BGR uint8
        x = torch.from_numpy(batch).cuda(non_blocking=True)
        x = x[..., [2, 1, 0]].permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - self.mean) / self.std
        with self.lock:
            out = self.engine.infer(x)
        out = F.normalize(out, dim=1)
        if self.color_weight <= 0:
            return out
        col = torch.from_numpy(np.stack([color_descriptor(c) for c in crops])).cuda()
        return torch.cat([out * (1 - self.color_weight) ** 0.5, col * self.color_weight ** 0.5], dim=1)
