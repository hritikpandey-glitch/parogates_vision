"""Build the "person using a phone" crop dataset from Open Images (boxes + visual relationships).

  phone/     a person whose box holds a Mobile phone box (the phone's centre inside the person, the phone small
             next to them: in a hand or at the ear), plus people labelled "holds" / "talk_on_phone" a phone
  no_phone/  people in photos without any phone, and the other people in photos with a phone (hard negatives:
             desks, laptops, cups, glasses, ...)

Crops are taken like the device takes them at run time (the person box plus 15% left/right, 5% top/bottom) and
saved with the longest side SIDE px, as an Ultralytics classification dataset (train/ val/ <class>/).

Input (in --raw): people-phones-*.csv  = Open Images box rows of people and phones (header-less, grep output),
                  *-annotations-vrd.csv = Open Images visual relationships.
Usage: python scripts/build_phone_dataset.py --raw data/training/phone_use/raw --out data/training/phone_use/cls
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np

PERSON = {"/m/01g317", "/m/04yx4", "/m/03bt1vf", "/m/01bl7v", "/m/05r655"}
PHONE = "/m/050k8"
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"
SIDE = 256
SPLIT_OF_FILE = {"validation": "validation", "test": "test", "train": "train"}


def box_rows(raw: Path):
    """(split, image, label, box) from the header-less grep output of the box CSVs. Columns: ImageID, Source,
    LabelName, Confidence, XMin, XMax, YMin, YMax, IsOccluded, IsTruncated, IsGroupOf, IsDepiction, ..."""
    for p in sorted(raw.glob("people-phones-*.csv")):
        split = next(v for k, v in SPLIT_OF_FILE.items() if k in p.name)
        with open(p) as f:
            for line in f:
                c = line.rstrip("\n").split(",")
                if len(c) < 12 or c[10] == "1" or c[11] == "1":   # skip groups ("crowd") and depictions (posters)
                    continue
                yield split, c[0], c[2], (float(c[4]), float(c[6]), float(c[5]), float(c[7]))


def vrd_holders(raw: Path):
    files = {"train": "oidv6-train-annotations-vrd.csv", "validation": "validation-annotations-vrd.csv",
             "test": "test-annotations-vrd.csv"}
    out = defaultdict(set)
    for split, name in files.items():
        p = raw / name
        if not p.exists():
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["LabelName1"] in PERSON and r["LabelName2"] == PHONE:
                    out[(split, r["ImageID"])].add((float(r["XMin1"]), float(r["YMin1"]), float(r["XMax1"]), float(r["YMax1"])))
    return out


def holds(person, phone) -> bool:
    """The phone's centre inside the person (a little margin for an outstretched hand) and the phone small."""
    x1, y1, x2, y2 = person
    w, h = x2 - x1, y2 - y1
    cx, cy = (phone[0] + phone[2]) / 2, (phone[1] + phone[3]) / 2
    inside = x1 - 0.1 * w <= cx <= x2 + 0.1 * w and y1 - 0.05 * h <= cy <= y2 + 0.05 * h
    small = (phone[2] - phone[0]) * (phone[3] - phone[1]) <= 0.35 * w * h
    return inside and small


def crop(img, box):
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - 0.15 * bw)), min(w, int(x2 + 0.15 * bw))
    y1, y2 = max(0, int(y1 - 0.05 * bh)), min(h, int(y2 + 0.05 * bh))
    if x2 - x1 < 48 or y2 - y1 < 48:
        return None
    c = img[y1:y2, x1:x2]
    s = SIDE / max(c.shape[:2])
    return cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA) if s < 1 else c


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-phone-images", type=int, default=6000)
    ap.add_argument("--neg-images", type=int, default=4000, help="photos without phones (people from them)")
    ap.add_argument("--max-neg-per-image", type=int, default=2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--val", type=float, default=0.12)
    args = ap.parse_args()
    random.seed(7)

    people, phones = defaultdict(list), defaultdict(list)
    for split, iid, label, box in box_rows(args.raw):
        if label == PHONE:
            phones[(split, iid)].append(box)
        elif label in PERSON and (box[2] - box[0]) * (box[3] - box[1]) >= 0.01:
            people[(split, iid)].append(box)
    extra = vrd_holders(args.raw)
    jobs = []
    for key, ps in people.items():
        ph = phones.get(key, [])
        pos = [p for p in ps if any(holds(p, q) for q in ph)] + list(extra.get(key, ()))
        if pos:
            neg = [p for p in ps if p not in pos and not any(holds(p, q) for q in ph)]
            jobs.append((key, pos, neg[:1]))
    random.shuffle(jobs)
    jobs = jobs[: args.max_phone_images]
    plain = [k for k in people if k not in phones]
    random.shuffle(plain)
    jobs += [(k, [], people[k][: args.max_neg_per_image]) for k in plain[: args.neg_images]]
    random.shuffle(jobs)
    n_pos = sum(len(j[1]) for j in jobs)
    n_neg = sum(len(j[2]) for j in jobs)
    print(f"people with phones in hand: {n_pos} (from {sum(1 for j in jobs if j[1])} photos); "
          f"people without: {n_neg}; photos to download: {len(jobs)}", flush=True)

    counts = defaultdict(int)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()

    def work(job):
        (split, iid), pos, neg = job
        try:
            data = urlopen(IMAGE_URL.format(split=split, id=iid), timeout=30).read()
        except Exception:
            return
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        sub = "val" if random.random() < args.val else "train"
        for n, (cls, b) in enumerate([("phone", b) for b in pos] + [("no_phone", b) for b in neg]):
            c = crop(img, b)
            if c is None:
                continue
            d = args.out / sub / cls
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{iid}_{n}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
            with lock:
                counts[f"{sub}/{cls}"] += 1
        with lock:
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"{done[0]}/{len(jobs)} photos ({done[0] / (time.time() - t0):.1f}/s) crops {dict(counts)}",
                      flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, jobs))
    print("done", dict(counts), flush=True)


if __name__ == "__main__":
    sys.exit(main())
