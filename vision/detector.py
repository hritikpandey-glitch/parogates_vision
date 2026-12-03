"""YOLO11 detector (TensorRT FP16 engine through Ultralytics; .pt fallback for development)."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detections:
    """Pixel-space detections. Also satisfies the Results-like interface ByteTrack expects."""

    xyxy: np.ndarray  # (N,4) float32
    conf: np.ndarray  # (N,)
    cls: np.ndarray   # (N,)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])

    @property
    def xywh(self) -> np.ndarray:
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    @staticmethod
    def empty() -> "Detections":
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))


class FastYolo:
    """YOLO11 TensorRT engine (the Ultralytics export: 4-byte length + JSON metadata + engine) run directly:
    resize on the CPU, letterbox / normalise / decode / NMS on the GPU. Same model and outputs as Ultralytics'
    predict, without its ~35 ms of per-call Python pre- and post-processing."""

    def __init__(self, path: Path):
        import json
        import struct

        import tensorrt as trt
        import torch

        self.torch = torch
        raw = Path(path).read_bytes()
        n = struct.unpack("<I", raw[:4])[0]
        meta = json.loads(raw[4:4 + n].decode("utf-8"))
        self.names = {int(k): v for k, v in meta["names"].items()}
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(raw[4 + n:])
        if self.engine is None:
            raise RuntimeError(f"could not load TensorRT engine {path}")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(x for x in names if self.engine.get_tensor_mode(x) == trt.TensorIOMode.INPUT)
        self.out = next(x for x in names if self.engine.get_tensor_mode(x) == trt.TensorIOMode.OUTPUT)
        shape = tuple(self.engine.get_tensor_shape(self.inp))
        if len(shape) != 4 or shape[0] != 1 or min(shape) < 1:
            raise RuntimeError(f"unsupported detector input {shape}")
        self.size = (int(shape[2]), int(shape[3]))
        self.x = torch.full((1, 3, *self.size), 114 / 255.0, dtype=torch.float32, device="cuda")
        self.y = torch.empty(tuple(self.engine.get_tensor_shape(self.out)), dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address(self.inp, self.x.data_ptr())
        self.ctx.set_tensor_address(self.out, self.y.data_ptr())
        self.stream = torch.cuda.Stream()
        self.speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}

    def _ema(self, k, v):
        self.speed[k] = v if self.speed[k] == 0 else self.speed[k] * 0.9 + v * 0.1

    def __call__(self, frame: np.ndarray, conf: float, iou: float, classes, max_det: int) -> Detections:
        import time

        import cv2
        from torchvision.ops import batched_nms

        torch = self.torch
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        H, W = self.size
        r = min(H / h, W / w)
        nh, nw = max(1, round(h * r)), max(1, round(w * r))
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nh, nw) != (h, w) else frame
        with torch.cuda.stream(self.stream):
            g = torch.from_numpy(np.ascontiguousarray(small)).to("cuda", non_blocking=True)
            self.x.fill_(114 / 255.0)
            self.x[0, :, :nh, :nw] = g.permute(2, 0, 1).flip(0).float() / 255.0   # BGR -> RGB, CHW, 0..1
            t1 = time.perf_counter()
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            p = self.y[0].T                                 # (anchors, 4 + classes)
            scores = p[:, 4:]
            if classes:
                keep_cls = torch.as_tensor(classes, device="cuda", dtype=torch.long)
                sc, ci = scores[:, keep_cls].max(1)
                ci = keep_cls[ci]
            else:
                sc, ci = scores.max(1)
            m = sc >= conf
            b, sc, ci = p[m, :4], sc[m], ci[m]
            if len(sc) > 30000:
                top = sc.topk(30000).indices
                b, sc, ci = b[top], sc[top], ci[top]
            xyxy = torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)
            k = batched_nms(xyxy, sc, ci, iou)[:max_det]
            xyxy = (xyxy[k] / r)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp(0, h)
            res = torch.cat([xyxy, sc[k, None], ci[k, None].float()], 1).cpu()   # waits for the stream
        t2 = time.perf_counter()
        self._ema("preprocess", (t1 - t0) * 1000)
        self._ema("inference", (t2 - t1) * 1000)   # engine + decode + NMS (one GPU sync)
        a = res.numpy()
        if not len(a):
            return Detections.empty()
        return Detections(a[:, :4].astype(np.float32), a[:, 4].astype(np.float32), a[:, 5].astype(np.float32))


class Detector:
    def __init__(self, model_path: Path, imgsz: int = 640):
        self.path = Path(model_path)
        self.imgsz = imgsz
        self.lock = threading.Lock()
        self.fast = None
        if self.path.suffix == ".engine":
            try:
                self.fast = FastYolo(self.path)
                self.fast(np.zeros((imgsz, imgsz, 3), np.uint8), 0.5, 0.5, None, 10)   # warm-up
                self.names = dict(self.fast.names)
                self.name_to_id = {v: k for k, v in self.names.items()}
                self.speed = self.fast.speed
                log.info("detector loaded (direct TensorRT)", extra={"model": str(model_path), "classes": len(self.names)})
                return
            except Exception:
                log.exception("direct TensorRT detector failed; using Ultralytics")
                self.fast = None
        from ultralytics import YOLO

        self.model = YOLO(str(model_path), task="detect")
        self.half = self.path.suffix != ".engine"  # engines carry their own precision
        # Warm-up (builds CUDA context / allocates engine buffers). For a TensorRT engine the class names are
        # only known once the predictor has loaded it, so read them from the warm-up result.
        extra = {"half": True} if self.half else {}
        warm = self.model.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, conf=0.5, verbose=False,
                                  **extra)[0]
        self.names: dict[int, str] = dict(warm.names)
        self.speed = {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}   # ms per call (EMA)
        self.name_to_id = {v: k for k, v in self.names.items()}
        log.info("detector loaded", extra={"model": str(model_path), "classes": len(self.names)})

    def class_ids(self, labels: list[str]) -> list[int]:
        return sorted({self.name_to_id[l] for l in labels if l in self.name_to_id})

    def detect(self, frame: np.ndarray, conf: float = 0.25, iou: float = 0.5,
               classes: list[int] | None = None, max_det: int = 300) -> Detections:
        with self.lock:
            if self.fast is not None:
                return self.fast(frame, conf, iou, classes, max_det)
            extra = {"half": True} if self.half else {}
            res = self.model.predict(frame, imgsz=self.imgsz, conf=conf, iou=iou, classes=classes,
                                     max_det=max_det, verbose=False, **extra)[0]
        for k, v in (res.speed or {}).items():
            if v is not None and k in self.speed:
                self.speed[k] = v if self.speed[k] == 0 else self.speed[k] * 0.9 + v * 0.1
        b = res.boxes
        if b is None or len(b) == 0:
            return Detections.empty()
        return Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                          b.cls.cpu().numpy().astype(np.float32))
