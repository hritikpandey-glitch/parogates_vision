"""Export YOLO11 and the DINOv2 embedder to TensorRT FP16 engines on this device.

    python scripts/export_engines.py                 # both
    python scripts/export_engines.py --only embedder
    python scripts/export_engines.py --embedder-weights runs/embedder/best.pt   # after train_embedder.py

Engines are device- and TensorRT-version specific: rebuild after a JetPack upgrade.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from vision.config import get_settings  # noqa: E402


# Hugging Face repo for each embedder name (weights only, safetensors; no remote code is executed).
HF_REPOS = {"dinov2_vits14": "facebook/dinov2-small", "dinov2_vitb14": "facebook/dinov2-base"}


class DinoEmbed(torch.nn.Module):
    """DINOv2 backbone returning the layer-normed CLS token (384-d for ViT-S/14)."""

    def __init__(self, backbone: torch.nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return self.backbone(pixel_values=x).pooler_output


def load_dinov2(name: str, cache_dir: Path, weights: str | None) -> torch.nn.Module:
    from transformers import Dinov2Model

    model = Dinov2Model.from_pretrained(HF_REPOS[name], cache_dir=str(cache_dir), use_safetensors=True,
                                        attn_implementation="eager")
    if weights:
        state = torch.load(weights, map_location="cpu")
        state = state.get("backbone", state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"loaded {weights}: missing={len(missing)} unexpected={len(unexpected)}")
    return fix_position_embeddings(model.eval(), 224)


def fix_position_embeddings(model, size: int):
    """HF DINOv2 re-interpolates its 37x37 position grid (bicubic) on every forward while tracing, and
    TensorRT 10.3 cannot build that Resize inside the fused transformer. Resize once here instead and make
    the embedding layer use the fixed table, so the exported graph contains no Resize."""
    import math

    import torch.nn.functional as F

    emb = model.embeddings
    pe = emb.position_embeddings.data
    cls_pe, patch_pe = pe[:, :1], pe[:, 1:]
    n, d, g = int(math.sqrt(patch_pe.shape[1])), pe.shape[-1], size // emb.patch_size
    grid = patch_pe.reshape(1, n, n, d).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(g, g), mode="bicubic", align_corners=False)
    emb.position_embeddings = torch.nn.Parameter(torch.cat([cls_pe, grid.permute(0, 2, 3, 1).reshape(1, g * g, d)], 1))
    emb.interpolate_pos_encoding = lambda embeddings, height, width: emb.position_embeddings
    return model


def build_trt(onnx_path: Path, engine_path: Path, input_name: str, max_batch: int, size: int):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, (1, 3, size, size), (8, 3, size, size), (max_batch, 3, size, size))
    config.add_optimization_profile(profile)
    t0 = time.time()
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise SystemExit("TensorRT build failed")
    engine_path.write_bytes(bytes(blob))
    print(f"built {engine_path} in {time.time() - t0:.0f}s")


def export_embedder(s, weights: str | None):
    name = s.embedder_model
    onnx_path = s.models_dir / f"{name}.onnx"
    engine_path = s.models_dir / f"{name}.engine"
    model = DinoEmbed(load_dinov2(name, s.path("models", "hf"), weights))
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = model(x).numpy()
    torch.onnx.export(
        model, x, str(onnx_path), input_names=["images"], output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    print(f"exported {onnx_path} (embedding dim {ref.shape[1]})")
    build_trt(onnx_path, engine_path, "images", s.embed_batch_max, 224)

    # Check the FP16 engine against the FP32 PyTorch model.
    from vision.embedder import TrtEmbedderEngine

    eng = TrtEmbedderEngine(engine_path)
    out = eng.infer(x.cuda()).float().cpu().numpy()
    a = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    b = out / np.linalg.norm(out, axis=1, keepdims=True)
    cos = (a * b).sum(1)
    print(f"FP16 engine vs FP32 torch cosine: {cos.round(5).tolist()}")
    if cos.min() < 0.99:
        raise SystemExit("engine output deviates from PyTorch; do not use it")


def export_detector(s, weights: str | None):
    from ultralytics import YOLO

    src = Path(weights) if weights else s.models_dir / f"{s.detector_model}.pt"
    model = YOLO(str(src))
    out = model.export(format="engine", half=True, imgsz=s.detector_imgsz, device=0, workspace=2,
                       batch=1, simplify=True)
    target = s.models_dir / f"{s.detector_model}.engine"
    if Path(out).resolve() != target.resolve():
        shutil.move(out, target)
    print(f"built {target}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["detector", "embedder"])
    ap.add_argument("--detector-weights", help="custom YOLO .pt (default <data>/models/<DETECTOR_MODEL>.pt)")
    ap.add_argument("--embedder-weights", help="fine-tuned DINOv2 state dict from train_embedder.py")
    args = ap.parse_args()
    s = get_settings()
    if args.only in (None, "embedder"):
        export_embedder(s, args.embedder_weights)
    if args.only in (None, "detector"):
        export_detector(s, args.detector_weights)


if __name__ == "__main__":
    main()
