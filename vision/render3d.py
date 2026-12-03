"""Headless multi-view rendering of product 3D models (pyrender over EGL on the Orin GPU).

Supported: glb, gltf, obj(+mtl), stl, ply (meshes and point clouds); fbx when the `assimp` CLI is
installed (converted to glb first). usdz is skipped.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import logging  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402

log = logging.getLogger(__name__)

RENDERABLE = {"glb", "gltf", "obj", "stl", "ply", "fbx"}
NEUTRAL_BGS = [(255, 255, 255), (205, 205, 205), (140, 140, 140), (60, 60, 60)]
Z_UP_FORMATS = {"stl", "ply"}  # CAD/scan formats are usually Z-up; glTF/OBJ/FBX are Y-up


class UnsupportedModel(Exception):
    pass


def _fix_obj_mtl(obj_path: Path, mtl_candidates: list[Path]) -> None:
    """The backend renames uploads, so `mtllib original.mtl` inside the .obj no longer matches.
    Copy the product's uploaded .mtl to the name the .obj expects."""
    try:
        head = obj_path.read_text(errors="ignore")[:200_000]
    except OSError:
        return
    for ref in re.findall(r"^mtllib\s+(.+?)\s*$", head, flags=re.M):
        target = obj_path.parent / ref
        if not target.exists() and mtl_candidates:
            shutil.copyfile(mtl_candidates[0], target)
            log.info("mapped mtl for obj", extra={"obj": obj_path.name, "mtl": mtl_candidates[0].name, "as": ref})


def _convert_fbx(path: Path) -> Path:
    out = path.with_suffix(".converted.glb")
    if out.exists():
        return out
    exe = shutil.which("assimp")
    if not exe:
        raise UnsupportedModel("fbx needs the assimp CLI (sudo apt install assimp-utils)")
    subprocess.run([exe, "export", str(path), str(out)], check=True, capture_output=True, timeout=300)
    return out


def load_scene(path: Path, fmt: str, siblings: list[Path] | None = None) -> trimesh.Scene:
    fmt = fmt.lower()
    if fmt == "usdz":
        raise UnsupportedModel("usdz is not supported")
    if fmt == "fbx":
        path, fmt = _convert_fbx(path), "glb"
    if fmt not in RENDERABLE:
        raise UnsupportedModel(f"{fmt} is not a renderable 3D format")
    if fmt == "obj":
        _fix_obj_mtl(path, [p for p in siblings or [] if p.suffix.lower() == ".mtl"])
    scene = trimesh.load(str(path), force="scene", process=False)
    if not scene.geometry:
        raise UnsupportedModel("model contains no geometry")
    return scene


def _look_at(eye: np.ndarray, target=np.zeros(3), up=np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f)
    if abs(np.dot(f, up)) > 0.999:
        up = np.array([0.0, 0.0, -1.0])
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, -f, eye
    return m


def _normaliser(scene: trimesh.Scene, fmt: str) -> np.ndarray:
    """Centre the model, scale its bounding sphere to radius 1, rotate Z-up formats to Y-up."""
    lo, hi = scene.bounds
    centre = (lo + hi) / 2
    radius = max(np.linalg.norm(hi - lo) / 2, 1e-9)
    t = np.eye(4)
    t[:3, 3] = -centre
    s = np.diag([1 / radius] * 3 + [1])
    r = np.eye(4)
    if fmt in Z_UP_FORMATS:
        r = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    return r @ s @ t


def _composite(rgba: np.ndarray, bg: np.ndarray | tuple) -> np.ndarray:
    """Crop to the object (6% margin) and alpha-blend onto a background. Returns BGR."""
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 8)
    if len(xs) < 50:
        return None
    h, w = alpha.shape
    mx, my = int((xs.max() - xs.min()) * 0.06) + 2, int((ys.max() - ys.min()) * 0.06) + 2
    x1, x2 = max(xs.min() - mx, 0), min(xs.max() + mx + 1, w)
    y1, y2 = max(ys.min() - my, 0), min(ys.max() + my + 1, h)
    fg = rgba[y1:y2, x1:x2, :3][..., ::-1].astype(np.float32)
    a = (rgba[y1:y2, x1:x2, 3:4].astype(np.float32)) / 255.0
    if isinstance(bg, tuple):
        back = np.empty_like(fg)
        back[:] = bg
    else:
        back = cv2.resize(bg, (x2 - x1, y2 - y1)).astype(np.float32)
    return (fg * a + back * (1 - a)).clip(0, 255).astype(np.uint8)


def render_views(path: Path, fmt: str, size: int = 320, azimuth_step: int = 15,
                 elevations: list[float] = (-10, 15, 35), plant_backgrounds: list[np.ndarray] | None = None,
                 siblings: list[Path] | None = None, seed: int = 0) -> list[np.ndarray]:
    """Render the model from every (azimuth, elevation) and return BGR crops ready for embedding."""
    import pyrender

    rng = random.Random(seed)
    tscene = load_scene(path, fmt, siblings)
    norm = _normaliser(tscene, fmt.lower())

    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.35, 0.35, 0.35])
    for node_name in tscene.graph.nodes_geometry:
        transform, geom_name = tscene.graph[node_name]
        geom = tscene.geometry[geom_name]
        pose = norm @ transform
        if isinstance(geom, trimesh.PointCloud):
            colors = geom.colors if len(getattr(geom, "colors", [])) else None
            mesh = pyrender.Mesh.from_points(geom.vertices, colors=colors)
        elif isinstance(geom, trimesh.Trimesh):
            if len(geom.faces) == 0:
                continue
            mesh = pyrender.Mesh.from_trimesh(geom, smooth=False)
        else:
            continue
        scene.add(mesh, pose=pose)

    yfov = np.deg2rad(40)
    dist = 1.0 / np.sin(yfov / 2) * 1.1
    cam = pyrender.PerspectiveCamera(yfov=yfov, znear=0.05, zfar=20)
    cam_node = scene.add(cam)
    key = scene.add(pyrender.DirectionalLight(intensity=2.5))
    scene.add(pyrender.DirectionalLight(intensity=1.2), pose=_look_at(np.array([0.0, 3.0, 0.5])))

    renderer = pyrender.OffscreenRenderer(size, size)
    out = []
    try:
        i = 0
        for el in elevations:
            for az in range(0, 360, azimuth_step):
                a, e = np.deg2rad(az), np.deg2rad(el)
                eye = dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
                pose = _look_at(eye)
                scene.set_pose(cam_node, pose)
                scene.set_pose(key, pose)
                rgba, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
                crop = _composite(rgba, NEUTRAL_BGS[i % len(NEUTRAL_BGS)])
                if crop is not None:
                    out.append(crop)
                if plant_backgrounds:
                    bg = rng.choice(plant_backgrounds)
                    bh, bw = bg.shape[:2]
                    cs = min(bh, bw, max(size, min(bh, bw) // 3))
                    y, x = rng.randint(0, bh - cs), rng.randint(0, bw - cs)
                    crop = _composite(rgba, bg[y:y + cs, x:x + cs])
                    if crop is not None:
                        out.append(crop)
                i += 1
    finally:
        renderer.delete()
    return out
