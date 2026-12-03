"""Fine-tune the DINOv2 embedder with an ArcFace (additive angular margin) head, as InsightFace does for faces.

Training data (product id = class):
  DATA_DIR/crops/<productId>/*.jpg          crops saved automatically for accepted items with high similarity
  DATA_DIR/media/products/<productId>/*      the catalogue photos
  DATA_DIR/gallery/renders/<productId>/*.jpg sample 3D renders
Add your own folders with --extra DIR (same <productId>/*.jpg layout), e.g. hand-sorted crops of hard cases.

    python scripts/train_embedder.py --epochs 15
    python scripts/export_engines.py --only embedder --embedder-weights data/models/dinov2_vits14_arcface.pt
    # restart the service: the gallery is re-embedded automatically (the engine changed)

Only the last --train-blocks transformer blocks are trained (the rest stay frozen), which keeps memory low
enough for the Orin Nano and avoids forgetting. Stop the vision service while training.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from vision.config import get_settings  # noqa: E402
from vision.embedder import letterbox_square  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ArcFace(nn.Module):
    """cos(theta + m) for the true class, scaled by s (InsightFace's additive angular margin)."""

    def __init__(self, dim: int, n_classes: int, s: float = 30.0, m: float = 0.4):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        cos = F.linear(F.normalize(emb), F.normalize(self.w)).clamp(-1 + 1e-7, 1 - 1e-7)
        theta = torch.acos(cos)
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(labels, cos.shape[1]).bool()
        logits = torch.where(onehot, target, cos) * self.s
        return F.cross_entropy(logits, labels)


def collect(s, extra: list[str]) -> dict[int, list[Path]]:
    roots = [s.data_dir / "crops", s.data_dir / "media" / "products", s.data_dir / "gallery" / "renders"] + \
            [Path(e) for e in extra]
    data: dict[int, list[Path]] = {}
    for root in roots:
        if not root.exists():
            continue
        for d in root.iterdir():
            if d.is_dir() and d.name.isdigit():
                data.setdefault(int(d.name), []).extend(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    return {k: v for k, v in data.items() if len(v) >= 2}


class Crops(Dataset):
    def __init__(self, items: list[tuple[Path, int]], train: bool):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def _aug(self, img):
        h, w = img.shape[:2]
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        sc = random.uniform(0.85, 1.0)  # random crop
        ch, cw = int(h * sc), int(w * sc)
        y, x = random.randint(0, h - ch), random.randint(0, w - cw)
        img = img[y:y + ch, x:x + cw]
        a = random.uniform(-10, 10)
        m = cv2.getRotationMatrix2D((cw / 2, ch / 2), a, 1.0)
        img = cv2.warpAffine(img, m, (cw, ch), borderMode=cv2.BORDER_REPLICATE)
        # brightness / contrast only: hue carries product identity, so no colour jitter
        return cv2.convertScaleAbs(img, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-20, 20))

    def __getitem__(self, i):
        path, label = self.items[i]
        img = cv2.imread(str(path))
        if img is None:
            img = np.zeros((224, 224, 3), np.uint8)
        if self.train:
            img = self._aug(img)
        x = letterbox_square(img)[..., ::-1].astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), label


@torch.no_grad()
def retrieval_top1(model, loader_gallery, loader_query) -> float:
    def embs(loader):
        out, labels = [], []
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.float16):
                out.append(F.normalize(model(pixel_values=x.cuda()).pooler_output.float()))
            labels.append(y)
        return torch.cat(out), torch.cat(labels).cuda()
    model.eval()
    g, gl = embs(loader_gallery)
    q, ql = embs(loader_query)
    return (gl[(q @ g.T).argmax(1)] == ql).float().mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-blocks", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from scripts.export_engines import HF_REPOS
    from transformers import Dinov2Model

    s = get_settings()
    data = collect(s, args.extra)
    if len(data) < 2:
        raise SystemExit("need at least 2 products with >= 2 images each")
    classes = sorted(data)
    cidx = {pid: i for i, pid in enumerate(classes)}
    train_items, val_items = [], []
    rng = random.Random(0)
    for pid, paths in data.items():
        paths = sorted(paths)
        rng.shuffle(paths)
        n_val = max(1, len(paths) // 6)
        val_items += [(p, cidx[pid]) for p in paths[:n_val]]
        train_items += [(p, cidx[pid]) for p in paths[n_val:]]
    print(f"{len(classes)} products, {len(train_items)} train / {len(val_items)} val images")

    model = Dinov2Model.from_pretrained(HF_REPOS[s.embedder_model], cache_dir=str(s.path("models", "hf")),
                                        use_safetensors=True).cuda()
    for p in model.parameters():
        p.requires_grad = False
    for blk in model.encoder.layer[-args.train_blocks:]:
        for p in blk.parameters():
            p.requires_grad = True
    for p in model.layernorm.parameters():
        p.requires_grad = True
    head = ArcFace(model.config.hidden_size, len(classes)).cuda()

    tl = DataLoader(Crops(train_items, True), batch_size=args.batch, shuffle=True, num_workers=2, drop_last=True)
    gl = DataLoader(Crops(train_items, False), batch_size=64, num_workers=2)
    vl = DataLoader(Crops(val_items, False), batch_size=64, num_workers=2)
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr},
              {"params": head.parameters(), "lr": args.lr * 50}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    steps = args.epochs * max(len(tl), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * min(i / steps, 1))))
    scaler = torch.cuda.amp.GradScaler()

    print(f"before fine-tuning: val top-1 retrieval = {retrieval_top1(model, gl, vl):.3f}")
    best, out = -1.0, Path(args.out) if args.out else s.models_dir / f"{s.embedder_model}_arcface.pt"
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in tl:
            with torch.autocast("cuda", dtype=torch.float16):
                emb = model(pixel_values=x.cuda()).pooler_output
            loss = head(emb.float(), y.cuda())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        acc = retrieval_top1(model, gl, vl)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / max(len(tl), 1):.3f} val top-1 {acc:.3f}")
        if acc > best:
            best = acc
            torch.save(model.state_dict(), out)
    print(f"best val top-1 {best:.3f}; weights -> {out}\n"
          f"next: python scripts/export_engines.py --only embedder --embedder-weights {out}")


if __name__ == "__main__":
    main()
