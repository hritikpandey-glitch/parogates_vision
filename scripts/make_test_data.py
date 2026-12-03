"""Generate a synthetic test set with exact ground truth (no plant footage needed):

  mock_backend/catalog/1/  PRD-001 "Sunflower Oil 2L"  : product.json, bottle .glb, 3 photos
  mock_backend/catalog/2/  PRD-002 "Mineral Water 1.5L": product.json, bottle .glb, 3 photos
  (PRD-999 "Engine Oil 1L" is NOT registered: its items must be rejected)
  mock_backend/videos/synthetic_conveyor.mp4   H.264 720p30, items moving left -> right
  mock_backend/videos/synthetic_conveyor_gt.csv

The video is rendered with different lighting, camera height, scale, blur and noise than the catalogue
media, but it is still synthetic: it validates the pipeline, not real-world accuracy.

    python scripts/make_test_data.py [--seconds 60] [--seed 7]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pyrender  # noqa: E402
import trimesh  # noqa: E402

from vision.render3d import _look_at  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "mock_backend"
W, H, FPS = 1280, 720, 30

# (radius, height) profile points, bottom -> top; color bands as (z_from, z_to, rgb)
PRODUCTS = {
    "PRD-001": dict(id=1, name="Sunflower Cooking Oil 2L", sku="OIL-SUN-2L", category="Edible Oils",
                    profile=[(0, 0), (0.55, 0), (0.6, 0.05), (0.6, 1.6), (0.45, 2.0), (0.22, 2.25), (0.22, 2.5), (0, 2.5)],
                    bands=[(0, 2.25, (235, 190, 30)), (0.55, 1.35, (30, 120, 40)), (2.25, 2.5, (200, 30, 30))],
                    registered=True),
    "PRD-002": dict(id=2, name="Mineral Water 1.5L", sku="WAT-15", category="Beverages",
                    profile=[(0, 0), (0.42, 0), (0.45, 0.05), (0.45, 0.4), (0.4, 0.5), (0.45, 0.6), (0.45, 2.0),
                             (0.3, 2.45), (0.16, 2.65), (0.16, 2.9), (0, 2.9)],
                    bands=[(0, 2.65, (150, 200, 235)), (0.9, 1.5, (20, 60, 170)), (2.65, 2.9, (245, 245, 245))],
                    registered=True),
    "PRD-999": dict(id=999, name="Engine Oil 1L (not registered)", sku="ENG-1L", category="Lubricants",
                    profile=[(0, 0), (0.5, 0), (0.55, 0.05), (0.55, 1.2), (0.35, 1.55), (0.2, 1.65), (0.2, 1.9), (0, 1.9)],
                    bands=[(0, 1.65, (30, 30, 30)), (0.3, 0.95, (220, 100, 20)), (1.65, 1.9, (230, 200, 0))],
                    registered=False),
}


def bottle_mesh(spec) -> trimesh.Trimesh:
    # Duplicate profile points at band edges so vertex colours change sharply.
    edges = sorted({z for a, b, _ in spec["bands"] for z in (a, b)})
    prof = spec["profile"]
    pts = []
    for (r0, z0), (r1, z1) in zip(prof[:-1], prof[1:]):
        pts.append((r0, z0))
        for e in edges:
            if min(z0, z1) < e < max(z0, z1):
                t = (e - z0) / (z1 - z0)
                r = r0 + t * (r1 - r0)
                pts += [(r, e - 0.002 * np.sign(z1 - z0)), (r, e + 0.002 * np.sign(z1 - z0))]
    pts.append(prof[-1])
    mesh = trimesh.creation.revolve(np.array(pts), sections=64)
    z = mesh.vertices[:, 2]
    colors = np.tile(np.array([200, 200, 200, 255], np.uint8), (len(z), 1))
    for a, b, rgb in spec["bands"]:  # later bands paint over earlier ones
        colors[(z >= a) & (z <= b), :3] = rgb
    mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=colors)
    return mesh


def render_sprite(mesh, yaw_deg, elev_deg, size, light, seed=0):
    m = mesh.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # Z-up -> Y-up
    m.apply_translation(-m.bounds.mean(0))
    m.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(yaw_deg), [0, 1, 0]))
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[light * 0.35] * 3)
    scene.add(pyrender.Mesh.from_trimesh(m, smooth=True))
    e = np.deg2rad(elev_deg)
    eye = 4.6 * np.array([0, np.sin(e), np.cos(e)])
    pose = _look_at(eye)
    scene.add(pyrender.PerspectiveCamera(yfov=np.deg2rad(40)), pose=pose)
    scene.add(pyrender.DirectionalLight(intensity=2.2 * light), pose=_look_at(np.array([1.5, 3, 2.5])))
    scene.add(pyrender.DirectionalLight(intensity=0.8 * light), pose=_look_at(np.array([-2, 1, 2])))
    r = pyrender.OffscreenRenderer(size, size)
    rgba, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA)
    r.delete()
    ys, xs = np.nonzero(rgba[..., 3] > 8)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def write_catalog(meshes):
    cat = ROOT / "catalog"
    cat.mkdir(parents=True, exist_ok=True)
    for code, spec in PRODUCTS.items():
        if not spec["registered"]:
            continue
        d = cat / str(spec["id"])
        d.mkdir(exist_ok=True)
        (d / "product.json").write_text(json.dumps({
            "id": spec["id"], "code": code, "name": spec["name"], "sku": spec["sku"], "category": spec["category"],
            "detectionLabel": "bottle", "dimensions": {"length": 11, "width": 11, "height": 31, "unit": "cm"},
            "updatedAt": "2026-10-29T09:58:00Z"}, indent=2))
        glb = meshes[code].copy()
        glb.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # glTF is Y-up
        glb.export(d / f"{code.lower()}.glb")
        # "Photos": product on a white table, three angles.
        for i, (yaw, elev) in enumerate([(0, 8), (120, 20), (240, 0)]):
            spr = render_sprite(meshes[code], yaw, elev, 520, light=1.1)
            canvas = np.full((640, 640, 3), 245, np.uint8)
            h, w = spr.shape[:2]
            y0, x0 = (640 - h) // 2, (640 - w) // 2
            a = spr[..., 3:4] / 255.0
            canvas[y0:y0 + h, x0:x0 + w] = (spr[..., :3][..., ::-1] * a + canvas[y0:y0 + h, x0:x0 + w] * (1 - a))
            cv2.imwrite(str(d / f"photo_{i + 1}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"catalog: {d}")


def make_video(meshes, seconds, seed):
    rng = random.Random(seed)
    out_dir = ROOT / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "synthetic_conveyor.mp4"
    # Sprite bank: 12 yaw angles per product, rendered with plant-like lighting from a higher camera.
    bank = {code: [render_sprite(meshes[code], yaw, 28, 260, light=0.85) for yaw in range(0, 360, 30)]
            for code in PRODUCTS}
    speed = 330 / FPS  # px per frame
    items, t = [], 1.0
    weights = {"PRD-001": 0.45, "PRD-002": 0.4, "PRD-999": 0.15}
    while t < seconds - 6:
        code = rng.choices(list(weights), weights=list(weights.values()))[0]
        scale = rng.uniform(0.62, 0.78)
        items.append(dict(code=code, start=int(t * FPS), y=rng.uniform(395, 445), scale=scale,
                          sprite=rng.choice(bank[code])))
        t += rng.uniform(0.95, 1.6)
    gst = (f"appsrc ! videoconvert ! video/x-raw,format=I420 ! x264enc speed-preset=fast bitrate=5000 key-int-max=60 "
           f"! h264parse ! mp4mux ! filesink location={path}")
    vw = cv2.VideoWriter(gst, cv2.CAP_GSTREAMER, 0, FPS, (W, H), True)
    if not vw.isOpened():
        raise SystemExit("cannot open GStreamer x264 writer")
    base = np.full((H, W, 3), (95, 100, 105), np.uint8)
    cv2.rectangle(base, (0, 250), (W, 560), (48, 48, 50), -1)                  # belt
    cv2.rectangle(base, (0, 236), (W, 250), (150, 150, 155), -1)               # rails
    cv2.rectangle(base, (0, 560), (W, 574), (150, 150, 155), -1)
    nframes = seconds * FPS
    for f in range(nframes):
        img = base.copy()
        off = int(f * speed) % 80
        for x in range(-80 + off, W, 80):                                       # moving belt seams
            cv2.line(img, (x, 252), (x, 558), (62, 62, 64), 3)
        for it in items:
            x = -120 + (f - it["start"]) * speed
            if x < -200 or x > W + 200:
                continue
            spr = it["sprite"]
            sh, sw = int(spr.shape[0] * it["scale"]), int(spr.shape[1] * it["scale"])
            spr = cv2.resize(spr, (sw, sh), interpolation=cv2.INTER_AREA)
            cx, by = int(x), int(it["y"] + 90)
            x0, y0 = cx - sw // 2, by - sh
            xa, xb = max(x0, 0), min(x0 + sw, W)
            if xb <= xa:
                continue
            s = spr[:, xa - x0:xb - x0]
            a = s[..., 3:4] / 255.0
            # soft shadow
            cv2.ellipse(img, (cx + 10, by), (sw // 2, 10), 0, 0, 360, (30, 30, 32), -1)
            roi = img[y0:y0 + sh, xa:xb]
            roi[:] = (s[..., :3][..., ::-1] * a + roi * (1 - a)).astype(np.uint8)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        noise = np.random.default_rng(f).normal(0, 3.0, img.shape).astype(np.int16)
        vw.write(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    vw.release()
    gt = {}
    for it in items:
        gt[it["code"]] = gt.get(it["code"], 0) + 1
    with open(out_dir / "synthetic_conveyor_gt.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["product", "count"])
        for code, n in sorted(gt.items()):
            w.writerow([code if PRODUCTS[code]["registered"] else "REJECTED", n])
    # Per-item ground truth: the frame at which each item's centre crosses x = 0.5.
    with open(out_dir / "synthetic_conveyor_items.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "product"])
        for it in items:
            code = it["code"] if PRODUCTS[it["code"]]["registered"] else "REJECTED"
            w.writerow([int(it["start"] + (W / 2 + 120) / speed), code])
    print(f"video: {path} ({seconds}s, {len(items)} items) ground truth: {gt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    meshes = {code: bottle_mesh(spec) for code, spec in PRODUCTS.items()}
    write_catalog(meshes)
    make_video(meshes, args.seconds, args.seed)


if __name__ == "__main__":
    main()
