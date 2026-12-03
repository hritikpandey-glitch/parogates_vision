"""Train the "person using a phone" classifier and export it as a TensorRT engine for the device.

Usage: python scripts/train_phone_cls.py --data data/training/phone_use/cls [--epochs 30]
Writes data/models/phone_use_cls.engine (and the .pt next to it).
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def no_pinned_memory():
    """Jetson: pinned host memory comes from the small CMA pool (256 MB, usually full on a desktop), so the
    loader's pinned buffers fail with NvMap error 12. Load batches without pinning."""
    import ultralytics.data as data
    import ultralytics.data.build as build
    import ultralytics.models.yolo.classify.train as cls_train
    import ultralytics.models.yolo.classify.val as cls_val
    original = build.build_dataloader

    def build_dataloader(*a, **kw):
        kw["pin_memory"] = False
        return original(*a, **kw)

    for mod in (build, data, cls_train, cls_val):
        if hasattr(mod, "build_dataloader"):
            mod.build_dataloader = build_dataloader


def main():
    from ultralytics import YOLO
    no_pinned_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=224)
    args = ap.parse_args()
    models = ROOT / "data" / "models"
    model = YOLO(str(models / "yolo11s-cls.pt") if (models / "yolo11s-cls.pt").exists() else "yolo11s-cls.pt")
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=2,
                project=str(ROOT / "data" / "training" / "runs"), name="phone_use_cls", exist_ok=True,
                patience=8, cos_lr=True, fliplr=0.5, hsv_v=0.5, hsv_s=0.6, degrees=8, erasing=0.3,
                plots=False, verbose=False)
    best = ROOT / "data" / "training" / "runs" / "phone_use_cls" / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(args.data), imgsz=args.imgsz, batch=args.batch, plots=False, verbose=False)
    print(f"validation top-1 accuracy: {metrics.top1:.4f}", flush=True)
    shutil.copy(best, models / "phone_use_cls.pt")
    engine = YOLO(str(models / "phone_use_cls.pt")).export(format="engine", half=True, imgsz=args.imgsz, batch=1,
                                                            device=0, workspace=1)
    print("engine:", engine, flush=True)


if __name__ == "__main__":
    main()
