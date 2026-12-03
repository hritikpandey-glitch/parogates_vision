"""Fine-tune YOLO11 on labelled plant frames (single class `item`, or one class per product).

Workflow
  1. extract    pull frames from plant videos             -> <out>/frames/*.jpg
  2. autolabel  label them with the current model          -> YOLO dataset (images/, labels/, data.yaml)
  3. correct the boxes in any YOLO-format tool (CVAT, Label Studio, labelImg); delete wrong ones, add missed ones
  4. train      fine-tune, then export the TensorRT engine

    python scripts/train_detector.py extract   --video plant.mp4 --every 15 --out data/datasets/det1
    python scripts/train_detector.py autolabel --out data/datasets/det1 [--coco-classes bottle,cup] [--conf 0.3]
    python scripts/train_detector.py train     --data data/datasets/det1/data.yaml --epochs 80
    python scripts/export_engines.py --only detector --detector-weights data/models/yolo11s_plant.pt
    # then set DETECTOR_MODEL=yolo11s_plant in .env and restart the service

With a single `item` class, set every product's detectionLabel to "" in the dashboard (or the classes
will not exist in the new model and the node will keep all classes, which is what you want anyway).
Training on the Orin Nano is slow but works; stop the vision service first to free memory.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from vision.config import get_settings  # noqa: E402


def extract(args):
    out = Path(args.out) / "frames"
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    i = n = 0
    stem = Path(args.video).stem
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(str(out / f"{stem}_{i:07d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
        i += 1
    print(f"{n} frames -> {out}")


def autolabel(args):
    from ultralytics import YOLO

    s = get_settings()
    root = Path(args.out)
    frames = sorted((root / "frames").glob("*.jpg"))
    if not frames:
        raise SystemExit(f"no frames in {root / 'frames'}; run `extract` first")
    model = YOLO(str(args.model or s.detector_path()), task="detect")
    keep = None
    if args.coco_classes:
        name_to_id = {v: k for k, v in model.names.items()}
        keep = [name_to_id[c] for c in args.coco_classes.split(",") if c in name_to_id]
    random.Random(0).shuffle(frames)
    n_val = max(1, int(len(frames) * args.val))
    for split, items in (("val", frames[:n_val]), ("train", frames[n_val:])):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in items:
            res = model.predict(str(f), conf=args.conf, classes=keep, verbose=False)[0]
            lines = []
            for b in res.boxes:
                x, y, w, h = b.xywhn[0].tolist()
                lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}")  # single class: item
            shutil.copy(f, root / "images" / split / f.name)
            (root / "labels" / split / f"{f.stem}.txt").write_text("\n".join(lines))
    (root / "data.yaml").write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: item\n")
    print(f"labelled {len(frames)} frames ({n_val} val). Correct the boxes in labels/, then run `train`.")


def train(args):
    from ultralytics import YOLO

    s = get_settings()
    model = YOLO(args.base or str(s.models_dir / f"{s.detector_model}.pt"))
    r = model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=2,
                    device=0, project=str(s.path("runs", "detector")), name=args.name, exist_ok=True,
                    patience=20, cache=False, amp=True)
    best = Path(r.save_dir) / "weights" / "best.pt"
    target = s.models_dir / f"{args.name}.pt"
    shutil.copy(best, target)
    print(f"best weights -> {target}\nnext: python scripts/export_engines.py --only detector --detector-weights {target}"
          f"\n      and set DETECTOR_MODEL={args.name} in .env")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--video", required=True)
    e.add_argument("--every", type=int, default=15)
    e.add_argument("--out", required=True)
    a = sub.add_parser("autolabel")
    a.add_argument("--out", required=True)
    a.add_argument("--model", help="weights to label with (default: current detector)")
    a.add_argument("--coco-classes", help="only keep these COCO classes when auto-labelling")
    a.add_argument("--conf", type=float, default=0.3)
    a.add_argument("--val", type=float, default=0.15)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--base", help="starting weights (default <data>/models/<DETECTOR_MODEL>.pt)")
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--name", default="yolo11s_plant")
    args = ap.parse_args()
    {"extract": extract, "autolabel": autolabel, "train": train}[args.cmd](args)


if __name__ == "__main__":
    main()
