"""Measure counting / recognition accuracy on a video with known counts and tune acceptThreshold.

    python scripts/evaluate.py --video conveyor.mp4 --gt counts.csv --line 0.5,0,0.5,1
    python scripts/evaluate.py --messages data/run.jsonl --gt counts.csv     # reuse a previous dry run

counts.csv:  product,count        (product = product code, or REJECTED for items not in the catalog)
Optional --items items.csv: frame,product  (one row per item, the frame where it crosses the line). With it,
per-product precision/recall are exact (items matched by frame); without it they are estimated from counts.

The video is processed once; every counted item's topMatches is then re-decided offline for each candidate
threshold, so the sweep is instant.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_video(args) -> Path:
    out = ROOT / "data" / f"eval_{Path(args.video).stem}.jsonl"
    cmd = [sys.executable, "-m", "vision.run", "--source", args.video, "--dry-run", "--quiet", "--threshold", "0",
           "--no-video"]
    cmd += ["--line", args.line] if args.line else ["--mode", "track"]
    if args.catalog_dir:
        cmd += ["--catalog-dir", args.catalog_dir]
    print("running:", " ".join(cmd), file=sys.stderr)
    with open(out, "w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, check=True)
    return out


def load_items(messages: Path) -> tuple[list[dict], dict[int, str]]:
    items, codes = [], {}
    for line in open(messages):
        m = json.loads(line)
        if m["type"] == "item.counted":
            items.append(m)
            if m.get("product"):
                codes[m["product"]["id"]] = m["product"]["code"]
    return items, codes


def decide(item: dict, threshold: float, codes: dict[int, str]) -> str:
    top = item.get("topMatches") or []
    if not top or top[0]["similarity"] < threshold:
        return "REJECTED"
    return codes.get(top[0]["productId"], str(top[0]["productId"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--messages", help="JSONL from a previous `vision.run --dry-run --threshold 0` run")
    ap.add_argument("--gt", required=True)
    ap.add_argument("--items")
    ap.add_argument("--line", help="x1,y1,x2,y2; omit for track mode")
    ap.add_argument("--catalog-dir")
    ap.add_argument("--codes", help="productId=code,... if the run accepted nothing (codes unknown)")
    args = ap.parse_args()
    if not args.messages and not args.video:
        ap.error("--video or --messages is required")

    messages = Path(args.messages) if args.messages else run_video(args)
    items, codes = load_items(messages)
    if args.codes:
        codes.update({int(k): v for k, v in (kv.split("=") for kv in args.codes.split(","))})
    if args.catalog_dir:
        for pj in Path(args.catalog_dir).glob("*/product.json"):
            p = json.loads(pj.read_text())
            codes.setdefault(int(p["id"]), p.get("code", str(p["id"])))
    gt = {r["product"]: int(r["count"]) for r in csv.DictReader(open(args.gt))}
    gt_total = sum(gt.values())
    per_item = [(int(r["frame"]), r["product"]) for r in csv.DictReader(open(args.items))] if args.items else None

    total = len(items)
    track_ids = [i["trackId"] for i in items]
    print(f"\nCOUNTING  counted {total} / ground truth {gt_total}  error {total - gt_total:+d} "
          f"({(total - gt_total) / max(gt_total, 1) * 100:+.2f} %)   duplicate track ids: "
          f"{len(track_ids) - len(set(track_ids))}")

    truth = None
    if per_item:
        used, truth = set(), []
        for it in items:
            cand = [(abs(f - it["frameIndex"]), k) for k, (f, _) in enumerate(per_item) if k not in used]
            d, k = min(cand) if cand else (1e9, -1)
            if d <= 15:
                used.add(k)
                truth.append(per_item[k][1])
            else:
                truth.append(None)

    labels = sorted(set(gt) | {"REJECTED"})
    print("\nTHRESHOLD SWEEP (re-deciding each counted item offline)")
    print(f"{'thr':>5} {'acc':>6} {'rejRate':>7} " + " ".join(f"{l[:10]:>10}" for l in labels))
    best = None
    for t in [x / 100 for x in range(40, 91, 2)]:
        pred = [decide(i, t, codes) for i in items]
        cnt = Counter(pred)
        if truth:
            acc = sum(p == g for p, g in zip(pred, truth) if g) / max(sum(1 for g in truth if g), 1)
        else:
            acc = 1 - sum(abs(cnt.get(l, 0) - gt.get(l, 0)) for l in labels) / max(2 * gt_total, 1)
        print(f"{t:5.2f} {acc:6.3f} {cnt.get('REJECTED', 0) / max(total, 1):7.3f} "
              + " ".join(f"{cnt.get(l, 0):>4}/{gt.get(l, 0):<5}" for l in labels))
        if best is None or acc > best[1] + 1e-9:
            best = (t, acc, pred)
    t, acc, pred = best
    # Prefer the middle of the best plateau, not its edge.
    plateau = [x / 100 for x in range(40, 91, 2)
               if abs((sum(p == g for p, g in zip([decide(i, x / 100, codes) for i in items], truth) if g)
                       / max(sum(1 for g in truth if g), 1) if truth else
                       1 - sum(abs(Counter(decide(i, x / 100, codes) for i in items).get(l, 0) - gt.get(l, 0))
                               for l in labels) / max(2 * gt_total, 1)) - acc) < 1e-9]
    t = plateau[len(plateau) // 2]
    pred = [decide(i, t, codes) for i in items]
    print(f"\nRECOMMENDED acceptThreshold = {t:.2f}  (accuracy {acc:.3f}; best range {plateau[0]:.2f}-{plateau[-1]:.2f})")

    print("\nPER PRODUCT at the recommended threshold")
    print(f"{'product':>12} {'gt':>5} {'pred':>5} {'precision':>9} {'recall':>7}")
    for l in labels:
        if truth:
            tp = sum(1 for p, g in zip(pred, truth) if p == l and g == l)
            fp = sum(1 for p, g in zip(pred, truth) if p == l and g != l)
            fn = sum(1 for p, g in zip(pred, truth) if p != l and g == l)
            prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        else:  # estimated from counts only
            n = sum(1 for p in pred if p == l)
            prec = min(n, gt.get(l, 0)) / max(n, 1)
            rec = min(n, gt.get(l, 0)) / max(gt.get(l, 0), 1)
        print(f"{l:>12} {gt.get(l, 0):>5} {sum(1 for p in pred if p == l):>5} {prec:9.3f} {rec:7.3f}")
    if not truth:
        print("(precision/recall estimated from counts; pass --items for exact per-item values)")


if __name__ == "__main__":
    main()
