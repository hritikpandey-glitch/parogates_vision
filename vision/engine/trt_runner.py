"""Small TensorRT runner for engines with one input and one or more outputs (buffers are torch CUDA tensors)."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import torch


class TrtRunner:
    def __init__(self, path: Path):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f, trt.Runtime(self.logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"could not load TensorRT engine {path}")
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.input = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        lo, _, hi = self.engine.get_tensor_profile_shape(self.input, 0)
        self.min_shape, self.max_shape = tuple(lo), tuple(hi)
        self.max_batch = int(hi[0])
        self.stream = torch.cuda.Stream()
        self.lock = threading.Lock()

    def __call__(self, x: torch.Tensor) -> list[np.ndarray]:
        """x: float32 CUDA tensor in the engine's input layout. Returns the outputs as numpy arrays."""
        x = x.contiguous()
        with self.lock:
            self.context.set_input_shape(self.input, tuple(x.shape))
            self.context.set_tensor_address(self.input, x.data_ptr())
            outs = []
            for n in self.outputs:
                shape = tuple(self.context.get_tensor_shape(n))
                o = torch.empty(shape, dtype=torch.float32, device="cuda")
                self.context.set_tensor_address(n, o.data_ptr())
                outs.append(o)
            torch.cuda.current_stream().synchronize()
            self.context.execute_async_v3(self.stream.cuda_stream)
            self.stream.synchronize()
        return [o.cpu().numpy() for o in outs]
