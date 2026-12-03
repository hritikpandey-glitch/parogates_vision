"""Product catalog: fetch from the backend, download media into the SSD cache, diff versions."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

IMAGE_EXTS = {"jpg", "jpeg", "png", "webp", "gif", "bmp"}
MODEL_EXTS = {"glb", "gltf", "obj", "mtl", "stl", "fbx", "ply", "usdz", "bin"}


class CatalogEndpointMissing(Exception):
    """The cloud has no catalog endpoint (it was removed); recognition runs without registered products."""


@dataclass
class Media:
    id: int
    url: str
    kind: str          # "image" | "model"
    format: str        # file extension, lower case
    updated_at: str = ""
    is_primary: bool = False
    local_path: Path | None = None
    sha256: str = ""

    @property
    def basename(self) -> str:
        return os.path.basename(self.url.split("?")[0])


@dataclass
class Product:
    id: int
    code: str
    name: str
    sku: str = ""
    category: str = ""
    detection_label: str = ""
    dimensions: dict | None = None
    updated_at: str = ""
    images: list[Media] = field(default_factory=list)
    models: list[Media] = field(default_factory=list)


@dataclass
class Catalog:
    version: str
    generated_at: str
    products: list[Product]

    def by_id(self) -> dict[int, Product]:
        return {p.id: p for p in self.products}


def _ext(url: str, fmt: str | None) -> str:
    if fmt:
        return fmt.lower().lstrip(".")
    m = re.search(r"\.([A-Za-z0-9]+)$", url.split("?")[0])
    return m.group(1).lower() if m else ""


def parse_catalog(data: dict) -> Catalog:
    products = []
    for p in data.get("products", []):
        images = [Media(id=int(m["id"]), url=m["url"], kind="image", format=_ext(m["url"], m.get("format")),
                        updated_at=m.get("updatedAt") or "", is_primary=bool(m.get("isPrimary")))
                  for m in p.get("images") or []]
        models = [Media(id=int(m["id"]), url=m["url"], kind="model", format=_ext(m["url"], m.get("format")),
                        updated_at=m.get("updatedAt") or "")
                  for m in p.get("models") or []]
        products.append(Product(
            id=int(p["id"]), code=p.get("code") or str(p["id"]), name=p.get("name") or "",
            sku=p.get("sku") or "", category=p.get("category") or "",
            detection_label=(p.get("detectionLabel") or "").strip().lower(),
            dimensions=p.get("dimensions"), updated_at=p.get("updatedAt") or "", images=images, models=models))
    return Catalog(version=str(data.get("version") or ""), generated_at=data.get("generatedAt") or "",
                   products=products)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CatalogClient:
    """Talks to `GET {BACKEND_URL}{API_PREFIX}/vision/catalog` and mirrors media to the SSD.

    Media files are stored per product so that `.obj` / `.mtl` / textures sit in the same folder and
    relative references between them resolve. An index keyed by media id remembers url + updatedAt + hash,
    so a re-sync downloads only media that changed.
    """

    def __init__(self, settings):
        self.s = settings
        self.media_dir = settings.path("media")
        self.index_path = self.media_dir / "index.json"
        self.index: dict[str, dict] = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    @property
    def headers(self) -> dict:
        return {"X-Device-Key": self.s.vision_device_key}  # read per request, not cached at start-up

    def fetch(self) -> Catalog:
        with httpx.Client(timeout=30, headers=self.headers) as c:
            r = c.get(self.s.catalog_url)
            if r.status_code == 404:
                raise CatalogEndpointMissing(self.s.catalog_url)
            r.raise_for_status()
            body = r.json()
        if not body.get("success", False):
            raise RuntimeError(f"catalog request failed: {body.get('message')}")
        return parse_catalog(body.get("data") or {})

    def _abs_url(self, url: str) -> str:
        return url if re.match(r"^https?://", url) else f"{self.s.backend_base}{url if url.startswith('/') else '/' + url}"

    def materialise(self, catalog: Catalog) -> None:
        """Download every media file that is missing or changed; fill local_path/sha256."""
        with httpx.Client(timeout=120, headers=self.headers, follow_redirects=True) as c:
            for p in catalog.products:
                pdir = self.media_dir / "products" / str(p.id)
                pdir.mkdir(parents=True, exist_ok=True)
                for m in p.images + p.models:
                    key = f"{m.kind}:{m.id}"
                    entry = self.index.get(key)
                    dest = pdir / f"{m.id}_{m.basename}" if m.kind == "image" else pdir / m.basename
                    fresh = (entry and entry.get("url") == m.url and entry.get("updatedAt") == m.updated_at
                             and Path(entry.get("path", "")).exists())
                    if not fresh:
                        try:
                            tmp = dest.with_suffix(dest.suffix + ".part")
                            with c.stream("GET", self._abs_url(m.url)) as r:
                                r.raise_for_status()
                                with open(tmp, "wb") as f:
                                    for chunk in r.iter_bytes(1 << 20):
                                        f.write(chunk)
                            tmp.replace(dest)
                            entry = {"url": m.url, "updatedAt": m.updated_at, "path": str(dest),
                                     "sha256": sha256_file(dest), "productId": p.id}
                            self.index[key] = entry
                            log.info("media downloaded", extra={"productId": p.id, "media": key, "file": dest.name})
                        except Exception as e:
                            log.warning("media download failed", extra={"productId": p.id, "media": key,
                                                                          "url": m.url, "error": str(e)})
                            continue
                    m.local_path = Path(entry["path"])
                    m.sha256 = entry["sha256"]
        self._prune(catalog)
        self.index_path.write_text(json.dumps(self.index, indent=1))

    def _prune(self, catalog: Catalog) -> None:
        """Remove media (and whole product folders) that are no longer in the catalog."""
        live = {f"{m.kind}:{m.id}" for p in catalog.products for m in p.images + p.models}
        for key in [k for k in self.index if k not in live]:
            path = Path(self.index.pop(key).get("path", ""))
            path.unlink(missing_ok=True)
        live_pids = {str(p.id) for p in catalog.products}
        root = self.media_dir / "products"
        if root.exists():
            for d in root.iterdir():
                if d.is_dir() and d.name not in live_pids:
                    shutil.rmtree(d, ignore_errors=True)


def diff_catalogs(old: Catalog | None, new: Catalog) -> dict:
    """Which products were added / removed / changed (by updatedAt or media set)."""
    def sig(p: Product):
        return (p.updated_at, p.detection_label, tuple(sorted((m.kind, m.id, m.updated_at) for m in p.images + p.models)))

    old_map = {p.id: sig(p) for p in (old.products if old else [])}
    new_map = {p.id: sig(p) for p in new.products}
    return {
        "added": sorted(set(new_map) - set(old_map)),
        "removed": sorted(set(old_map) - set(new_map)),
        "changed": sorted(pid for pid in set(new_map) & set(old_map) if new_map[pid] != old_map[pid]),
    }


# --- local folder catalogs (test stub backend, CLI without a backend) --------------------------------

def scan_catalog_dir(root: Path, url_prefix: str = "/uploads/catalog") -> dict:
    """Build a contract-shaped catalog (`data` of GET /vision/catalog) from
    `root/<productId>/product.json` + the image / 3D files next to it."""
    import datetime as _dt

    products, sig = [], hashlib.sha1()
    for pdir in sorted((d for d in Path(root).iterdir() if d.is_dir() and (d / "product.json").exists()),
                       key=lambda d: d.name):
        meta = json.loads((pdir / "product.json").read_text())
        if meta.get("active", True) is False:
            continue
        pid = int(meta.get("id", pdir.name))
        images, models = [], []
        for f in sorted(pdir.iterdir()):
            ext = f.suffix.lower().lstrip(".")
            if f.name == "product.json" or not f.is_file() or ".converted." in f.name:
                continue
            st = f.stat()
            mid = int(hashlib.sha1(f"{pid}/{f.name}".encode()).hexdigest()[:7], 16)
            updated = f"{int(st.st_mtime)}-{st.st_size}"
            sig.update(f"{pid}/{f.name}/{updated}".encode())
            item = {"id": mid, "url": f"{url_prefix}/{pdir.name}/{f.name}", "updatedAt": updated}
            if ext in IMAGE_EXTS:
                images.append({**item, "isPrimary": not images})
            elif ext in MODEL_EXTS:
                models.append({**item, "format": ext})
        sig.update(json.dumps(meta, sort_keys=True).encode())
        products.append({
            "id": pid, "code": meta.get("code", f"PRD-{pid:03d}"), "name": meta.get("name", ""),
            "sku": meta.get("sku", ""), "category": meta.get("category", ""),
            "detectionLabel": meta.get("detectionLabel", ""), "dimensions": meta.get("dimensions"),
            "images": images, "models": models, "updatedAt": meta.get("updatedAt", ""),
        })
    return {"version": sig.hexdigest()[:16],
            "generatedAt": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "products": products}


class LocalCatalogClient:
    """Same interface as CatalogClient, reading a local catalog folder directly (no HTTP)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def fetch(self) -> Catalog:
        return parse_catalog(scan_catalog_dir(self.root))

    def materialise(self, catalog: Catalog) -> None:
        for p in catalog.products:
            for m in p.images + p.models:
                m.local_path = self.root / m.url.split("/")[-2] / m.basename
                m.sha256 = sha256_file(m.local_path)
