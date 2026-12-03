"""Product gallery: embeddings of every registered product's images and 3D renders, and matching.

Matching is face-recognition style: cosine similarity between L2-normalised embeddings, max similarity per
product (all vectors are kept, not a mean), then averaged over a track's votes.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .catalog import Catalog, CatalogEndpointMissing, Product, diff_catalogs

log = logging.getLogger(__name__)

PIPELINE_REV = "v1"  # bump to invalidate every cached embedding


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


@dataclass
class Decision:
    product_id: int | None
    similarity: float
    top_matches: list[dict]
    state: str = "pending"  # accepted | rejected (preview colour)


@dataclass
class Gallery:
    """Immutable snapshot. Jobs read `GalleryManager.current` each frame, so a rebuild swaps atomically."""

    version: str
    built_at: str
    product_ids: list[int]
    codes: dict[int, str]
    vectors: torch.Tensor           # [N, D] float16 on GPU, L2-normalised
    owner: torch.Tensor             # [N] long, index into product_ids
    skipped: list[dict] = field(default_factory=list)
    detector_classes: list[str] | None = None  # COCO labels to keep; None = all classes

    @property
    def size(self) -> int:
        return int(self.vectors.shape[0])

    def product_scores(self, emb: torch.Tensor) -> torch.Tensor:
        """emb [V, D] -> [V, P]: best similarity to any vector of each product."""
        v = emb.shape[0]
        sims = emb.to(self.vectors.dtype) @ self.vectors.T  # [V, N]
        out = torch.full((v, len(self.product_ids)), -1.0, device=sims.device, dtype=sims.dtype)
        return out.scatter_reduce(1, self.owner.unsqueeze(0).expand(v, -1), sims, reduce="amax").float()

    def decide(self, votes: torch.Tensor, accept_threshold: float, top_k: int = 3) -> Decision:
        if self.size == 0 or votes.shape[0] == 0:
            return Decision(None, 0.0, [])
        scores = self.product_scores(votes).mean(0)  # average over the track's votes
        k = min(top_k, scores.numel())
        vals, idx = scores.topk(k)
        top = [{"productId": self.product_ids[i], "similarity": round(float(v), 4)}
               for v, i in zip(vals.tolist(), idx.tolist())]
        best_sim = top[0]["similarity"]
        pid = top[0]["productId"] if best_sim >= accept_threshold else None
        return Decision(pid, best_sim, top)

    @staticmethod
    def empty(dim: int = 384) -> "Gallery":
        return Gallery("", "", [], {}, torch.zeros((0, dim), dtype=torch.float16, device="cuda"),
                       torch.zeros(0, dtype=torch.long, device="cuda"))


# --- image preparation -------------------------------------------------------------------------------

def read_image_bgr(path: Path) -> np.ndarray:
    """jpg/png/webp/gif/bmp -> BGR. Transparent pixels become white; GIFs use their first frame."""
    with Image.open(path) as im:
        im.seek(0)
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im)
        rgb = np.asarray(im.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def augment(img: np.ndarray) -> list[np.ndarray]:
    """Light augmentations: flip, ±10% scale, brightness/contrast, small rotations."""
    h, w = img.shape[:2]
    out = [img, cv2.flip(img, 1)]
    dy, dx = int(h * 0.05), int(w * 0.05)
    out.append(img[dy:h - dy, dx:w - dx])                                                  # zoom in 10%
    out.append(cv2.copyMakeBorder(img, dy, dy, dx, dx, cv2.BORDER_REPLICATE))             # zoom out 10%
    out.append(cv2.convertScaleAbs(img, alpha=1.15, beta=12))
    out.append(cv2.convertScaleAbs(img, alpha=0.85, beta=-12))
    for angle in (-8, 8):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out.append(cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE))
    return out


def crop_product(img: np.ndarray, detector, classes: list[int] | None, conf: float) -> tuple[np.ndarray, bool]:
    """Crop the main object out of a catalogue photo; fall back to the whole image."""
    dets = detector.detect(img, conf=conf, classes=classes)
    if len(dets) == 0:
        return img, False
    h, w = img.shape[:2]
    areas = (dets.xyxy[:, 2] - dets.xyxy[:, 0]) * (dets.xyxy[:, 3] - dets.xyxy[:, 1])
    i = int(np.argmax(areas * dets.conf))
    if areas[i] < 0.04 * w * h:
        return img, False
    x1, y1, x2, y2 = dets.xyxy[i]
    mx, my = (x2 - x1) * 0.04, (y2 - y1) * 0.04
    x1, y1 = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
    x2, y2 = int(min(x2 + mx, w)), int(min(y2 + my, h))
    return img[y1:y2, x1:x2], True


# --- builder -----------------------------------------------------------------------------------------

class GalleryBuilder:
    def __init__(self, settings, detector, embedder):
        self.s = settings
        self.detector = detector
        self.embedder = embedder
        self.cache_dir = settings.path("gallery", "cache")
        eng = settings.embedder_path()
        st = eng.stat() if eng.exists() else None
        tag = f"{PIPELINE_REV}|{embedder.descriptor_tag}|{eng.name}|{st.st_size if st else 0}|{int(st.st_mtime) if st else 0}|" \
              f"{settings.render_size}|{settings.render_azimuth_step}|{settings.render_elevations}|" \
              f"{settings.augment_images}"
        self.tag = hashlib.sha1(tag.encode()).hexdigest()[:10]

    def _plant_backgrounds(self) -> list[np.ndarray]:
        bgs = []
        for p in sorted(self.s.path("backgrounds").glob("*.jpg"))[:12]:
            im = cv2.imread(str(p))
            if im is not None:
                bgs.append(im)
        return bgs

    def _embed_images(self, imgs: list[np.ndarray]) -> np.ndarray:
        vecs = [self.embedder.embed(imgs[i:i + 16]).half().cpu().numpy() for i in range(0, len(imgs), 16)]
        return np.concatenate(vecs) if vecs else np.zeros((0, self.embedder.dim), np.float16)

    def media_vectors(self, product: Product, media, label_classes: list[int] | None,
                      plant_bgs: list[np.ndarray]) -> np.ndarray:
        from . import render3d

        cache = self.cache_dir / f"{media.kind}_{media.id}_{media.sha256[:16]}_{self.tag}.npy"
        if cache.exists():
            return np.load(cache)
        t0 = time.time()
        if media.kind == "image":
            img = read_image_bgr(media.local_path)
            crop, cropped = crop_product(img, self.detector, label_classes, self.s.gallery_crop_conf)
            imgs = augment(crop) if self.s.augment_images else [crop]
            if cropped:
                imgs.append(img)
        else:
            siblings = [m.local_path for m in product.models if m.local_path]
            imgs = render3d.render_views(media.local_path, media.format, size=self.s.render_size,
                                         azimuth_step=self.s.render_azimuth_step, elevations=self.s.elevations,
                                         plant_backgrounds=plant_bgs, siblings=siblings, seed=media.id)
            # Keep a few renders for inspection / training data.
            dbg = self.s.path("gallery", "renders", str(product.id))
            for j, im in enumerate(imgs[:: max(len(imgs) // 8, 1)][:8]):
                cv2.imwrite(str(dbg / f"{media.id}_{j}.jpg"), im)
        vecs = self._embed_images(imgs)
        np.save(cache, vecs)
        log.info("media embedded", extra={"productId": product.id, "media": f"{media.kind}:{media.id}",
                                          "vectors": len(vecs), "sec": round(time.time() - t0, 1)})
        return vecs

    def build(self, catalog: Catalog) -> Gallery:
        labels = [p.detection_label for p in catalog.products]
        known = [l for l in labels if l in self.detector.name_to_id]
        # Keep only the catalogue's detector classes, unless some product has no (or an unknown) label.
        detector_classes = sorted(set(known)) if labels and len(known) == len(labels) else None
        if labels and detector_classes is None:
            unknown = sorted({l or "<empty>" for l in labels if l not in self.detector.name_to_id})
            log.info("detector keeps all classes", extra={"labelsNotInModel": unknown})

        plant_bgs = self._plant_backgrounds()
        pids, codes, vec_list, owner, skipped = [], {}, [], [], []
        for p in catalog.products:
            label_cls = self.detector.class_ids([p.detection_label]) if p.detection_label else None
            label_cls = label_cls or None
            pv = []
            reasons = []
            for m in p.images + p.models:
                if m.local_path is None:
                    reasons.append(f"{m.kind} {m.id} not downloaded")
                    continue
                if m.kind == "model" and m.format in ("mtl", "bin"):
                    continue  # material / buffer sidecars of an obj / gltf
                try:
                    v = self.media_vectors(p, m, label_cls, plant_bgs)
                    if len(v):
                        pv.append(v)
                except Exception as e:
                    reasons.append(f"{m.kind} {m.id} ({m.format}): {e}")
                    log.warning("media skipped", extra={"productId": p.id, "media": f"{m.kind}:{m.id}",
                                                        "format": m.format, "error": str(e)})
            if not pv:
                reason = "no images or 3D models" if not (p.images or p.models) else "; ".join(reasons) or "no usable media"
                skipped.append({"productId": p.id, "reason": reason})
                continue
            idx = len(pids)
            pids.append(p.id)
            codes[p.id] = p.code
            arr = np.concatenate(pv)
            vec_list.append(arr)
            owner.extend([idx] * len(arr))

        dim = self.embedder.dim
        vectors = torch.from_numpy(np.concatenate(vec_list)) if vec_list else torch.zeros((0, dim), dtype=torch.float16)
        vectors = torch.nn.functional.normalize(vectors.float().cuda(), dim=1).half()
        g = Gallery(version=catalog.version, built_at=utcnow(), product_ids=pids, codes=codes, vectors=vectors,
                    owner=torch.tensor(owner, dtype=torch.long, device="cuda"), skipped=skipped,
                    detector_classes=detector_classes)
        self._prune_cache(catalog)
        return g

    def _prune_cache(self, catalog: Catalog):
        live = {f"{m.kind}_{m.id}_{(m.sha256 or '')[:16]}_{self.tag}" for p in catalog.products for m in p.images + p.models}
        for f in self.cache_dir.glob("*.npy"):
            if f.stem not in live:
                f.unlink(missing_ok=True)


# --- manager -----------------------------------------------------------------------------------------

class GalleryManager:
    """Polls the catalog, rebuilds the gallery in the background when its version changes,
    and swaps it in atomically for running jobs."""

    def __init__(self, settings, client, builder: GalleryBuilder):
        self.s = settings
        self.client = client
        self.builder = builder
        self.current: Gallery = Gallery.empty(builder.embedder.dim)
        self.catalog: Catalog | None = None
        self.synced_at: str | None = None
        self.last_error: str | None = None
        self.catalog_available = True       # false once the cloud answers 404 (endpoint removed)
        self.syncing = False
        self.first_sync = threading.Event()  # set after the first sync attempt, successful or not
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self):
        self._thread = threading.Thread(target=self._loop, daemon=True, name="catalog-sync")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._wake.set()

    def request_sync(self):
        self._wake.set()

    def _loop(self):
        while not self._stop.is_set():
            if self.s.cloud_base:
                self.sync_once()
            else:
                self.first_sync.set()  # no cloud configured; nothing to fetch
            self._wake.wait(self.s.catalog_poll_seconds)
            self._wake.clear()

    def sync_once(self, force: bool = False) -> bool:
        """Fetch the catalog; rebuild only if `version` changed. Returns True if a new gallery was swapped in."""
        with self._lock:
            self.syncing = True
            try:
                cat = self.client.fetch()
                if not force and self.catalog is not None and cat.version == self.catalog.version:
                    self.synced_at = utcnow()
                    self.last_error = None
                    return False
                diff = diff_catalogs(self.catalog, cat)
                t0 = time.time()
                self.client.materialise(cat)
                gallery = self.builder.build(cat)
                self.current = gallery  # atomic reference swap
                self.catalog = cat
                self.synced_at = utcnow()
                self.last_error = None
                log.info("gallery ready", extra={"version": cat.version, "products": len(cat.products),
                                                 "recognisable": len(gallery.product_ids),
                                                 "vectors": gallery.size, "sec": round(time.time() - t0, 1),
                                                 **{k: v for k, v in diff.items() if v}})
                return True
            except CatalogEndpointMissing as e:
                if self.catalog_available:
                    log.info("cloud has no catalog endpoint; skipping catalog sync", extra={"url": str(e)})
                self.catalog_available = False
                self.last_error = None
                return False
            except Exception as e:
                self.last_error = str(e)
                log.warning("catalog sync failed", extra={"error": str(e)})
                return False
            finally:
                self.syncing = False
                self.first_sync.set()

    def health(self) -> dict:
        g = self.current
        return {
            "version": g.version,
            "products": len(self.catalog.products) if self.catalog else 0,
            "recognisable": len(g.product_ids),
            "galleryVectors": g.size,
            "syncedAt": self.synced_at,
            "skipped": g.skipped,
            "syncing": self.syncing,
            "available": self.catalog_available,
            "lastError": self.last_error,
        }
