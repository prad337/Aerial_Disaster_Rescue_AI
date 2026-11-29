"""
dataset_audit.py  -  READ-ONLY audit of every person dataset in the project.

It never modifies, moves or deletes any image, label or checkpoint.
All results go to a NEW timestamped folder:  audit_outputs/dataset_audit_<time>/

What it checks
  1. Image sizes (how big are the originals?)
  2. Label validity (format, ranges, zero-area boxes, exact duplicate boxes, missing label files)
  3. Class distribution
  4. Person-box size distribution, in ORIGINAL pixels and AFTER resizing to imgsz (default 640)
  5. Exact duplicate files (MD5) across / within sets
  6. Near-duplicate images (64-bit difference hash) across / within sets
  7. Filename-based leakage heuristics (same sequence prefix, nearby frame numbers,
     "_N" crops of the same parent image)

Sets examined (missing ones are skipped with a message):
  pdd_train      pdd_yolo/images/train
  pdd_val        pdd_yolo/images/val
  external_test  external_eval/images
  p70_*          every folder called "images" found under dataset/70_percent

Run (PowerShell, from the project folder, venv active):
  python dataset_audit.py
Optional:
  python dataset_audit.py --imgsz 640 --near-dup-hamming 6
"""

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
SMALL_OBJECT_AREA = 32 * 32  # same operational definition as the earlier experiments

POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ----------------------------------------------------------------------
# Set discovery
# ----------------------------------------------------------------------
def discover_sets():
    sets = {}
    candidates = {
        "pdd_train": PROJECT / "pdd_yolo" / "images" / "train",
        "pdd_val": PROJECT / "pdd_yolo" / "images" / "val",
        "external_test": PROJECT / "external_eval" / "images",
    }
    for name, path in candidates.items():
        if path.is_dir():
            sets[name] = path
        else:
            print(f"[skip] {name}: folder not found -> {path}")

    p70 = PROJECT / "dataset" / "70_percent"
    if p70.is_dir():
        for images_dir in sorted(p70.rglob("images")):
            if images_dir.is_dir():
                tag = images_dir.parent.name.replace(" ", "_")
                sets[f"p70_{tag}"] = images_dir
    else:
        print(f"[skip] 70_percent: folder not found -> {p70}")
    return sets


def list_images(root):
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def label_path_for(image_path):
    """Replace the LAST path component called 'images' with 'labels' (YOLO convention)."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            break
    else:
        return None
    return Path(*parts).with_suffix(".txt")


# ----------------------------------------------------------------------
# Hashing
# ----------------------------------------------------------------------
def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash64(image):
    """64-bit difference hash: robust to re-encoding, small brightness changes and resizing."""
    small = image.convert("L").resize((9, 8), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return np.uint64(value)


def hamming_matrix_row(h, others):
    x = np.bitwise_xor(others, h).view(np.uint8).reshape(-1, 8)
    return POPCOUNT[x].sum(axis=1)


# ----------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------
def read_labels(label_path):
    """Returns (boxes, issues). boxes = list of (cls, xc, yc, w, h). Empty file = background image."""
    issues = []
    boxes = []
    if label_path is None or not label_path.exists():
        return None, ["missing_label_file"]
    with open(label_path, "r", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f, start=1):
            v = line.strip().split()
            if not v:
                continue
            if len(v) < 5:
                issues.append(f"line{n}:too_few_fields")
                continue
            try:
                cls = int(float(v[0]))
                xc, yc, w, h = map(float, v[1:5])
            except ValueError:
                issues.append(f"line{n}:non_numeric")
                continue
            if cls != 0:
                issues.append(f"line{n}:class_id_{cls}_not_person(0)")
            if len(v) > 5:
                issues.append(f"line{n}:extra_fields({len(v)})_polygon_or_conf")
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                issues.append(f"line{n}:out_of_range")
                continue
            if xc - w / 2 < -1e-3 or yc - h / 2 < -1e-3 or xc + w / 2 > 1 + 1e-3 or yc + h / 2 > 1 + 1e-3:
                issues.append(f"line{n}:box_leaves_image")
            boxes.append((cls, xc, yc, w, h))
    seen = set()
    for b in boxes:
        key = tuple(round(x, 5) for x in b)
        if key in seen:
            issues.append("exact_duplicate_box")
        seen.add(key)
    return boxes, issues


def quantiles(values, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {f"p{int(q * 100):02d}": float(np.quantile(arr, q)) for q in qs}


# ----------------------------------------------------------------------
# Filename heuristics
# ----------------------------------------------------------------------
DIGITS_RE = re.compile(r"\d{3,}")


def parse_name(stem):
    """Split a file stem into (sequence prefix, frame number, crop suffix).

    The frame number is the LAST run of >= 3 digits.
      '05_01_0538_4'  -> prefix '05_01_',   frame 538,  crop '4'
      '05_01_0100'    -> prefix '05_01_',   frame 100,  crop None
      '03_0383'       -> prefix '03_',      frame 383,  crop None
      '307_frame00770'-> prefix '307_frame',frame 770,  crop None
    """
    matches = list(DIGITS_RE.finditer(stem))
    if not matches:
        return stem, None, None
    m = matches[-1]
    tail = stem[m.end():].strip("_")
    crop = tail if tail.isdigit() else None
    return stem[:m.start()], int(m.group()), crop


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=640, help="training/inference size used to judge box size after resize")
    ap.add_argument("--near-dup-hamming", type=int, default=6, help="dHash distance <= this counts as near-duplicate")
    ap.add_argument("--frame-window", type=int, default=10, help="same-prefix frames within this distance are flagged as neighbours")
    args = ap.parse_args()

    sets = discover_sets()
    if not sets:
        print("ERROR: no dataset folders found. Run this script from the project folder.")
        sys.exit(1)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT / "audit_outputs" / f"dataset_audit_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    config = {
        "project": str(PROJECT),
        "imgsz": args.imgsz,
        "near_dup_hamming": args.near_dup_hamming,
        "frame_window": args.frame_window,
        "small_object_area_px2": SMALL_OBJECT_AREA,
        "sets": {k: str(v) for k, v in sets.items()},
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("=" * 70)
    print("DATASET AUDIT (read-only)")
    print("=" * 70)
    for k, v in sets.items():
        print(f"  {k:<28}{v}")
    print("Output:", out_dir)

    records = []          # one dict per image
    label_issue_rows = []
    summaries = {}

    for set_name, root in sets.items():
        images = list_images(root)
        print(f"\n[{set_name}] hashing and reading {len(images)} images ...")
        sizes = []
        box_counts = []
        orig_area, orig_side, resized_side = [], [], []
        class_counter = defaultdict(int)
        empty_images = 0
        missing_labels = 0
        label_issue_count = 0

        for i, path in enumerate(images, start=1):
            try:
                with Image.open(path) as im:
                    w, h = im.size
                    dh = dhash64(im)
            except Exception as exc:  # corrupt image
                label_issue_rows.append({"set": set_name, "file": str(path), "issue": f"unreadable_image:{exc}"})
                continue

            boxes, issues = read_labels(label_path_for(path))
            if boxes is None:
                missing_labels += 1
                boxes = []
            elif len(boxes) == 0:
                empty_images += 1
            for issue in issues:
                label_issue_count += 1
                label_issue_rows.append({"set": set_name, "file": str(path), "issue": issue})

            scale = args.imgsz / max(w, h)
            n_small = 0
            for cls, xc, yc, bw, bh in boxes:
                class_counter[cls] += 1
                pw, ph = bw * w, bh * h
                area = pw * ph
                orig_area.append(area)
                side = float(np.sqrt(area))
                orig_side.append(side)
                resized_side.append(side * scale)
                if area < SMALL_OBJECT_AREA:
                    n_small += 1

            prefix, frame, crop = parse_name(path.stem)
            records.append({
                "set": set_name,
                "file": str(path),
                "rel": str(path.relative_to(root)),
                "stem": path.stem,
                "category": path.relative_to(root).parts[0] if len(path.relative_to(root).parts) > 1 else "",
                "width": w, "height": h,
                "n_boxes": len(boxes), "n_small_boxes": n_small,
                "md5": md5_of(path),
                "dhash": int(dh),
                "prefix": prefix, "frame": frame, "crop": crop,
            })
            sizes.append((w, h))
            box_counts.append(len(boxes))
            if i % 100 == 0:
                print(f"   {i}/{len(images)}")

        n_boxes = int(sum(box_counts))
        summaries[set_name] = {
            "images": len(sizes),
            "images_with_missing_label_file": missing_labels,
            "images_with_empty_label_file(background)": empty_images,
            "label_issues": label_issue_count,
            "boxes": n_boxes,
            "boxes_per_image_mean": (n_boxes / len(sizes)) if sizes else 0,
            "boxes_per_image_median": statistics.median(box_counts) if box_counts else 0,
            "boxes_per_image_max": max(box_counts) if box_counts else 0,
            "class_counts": dict(class_counter),
            "unique_image_sizes": {f"{w}x{h}": c for (w, h), c in sorted(
                ((s, sizes.count(s)) for s in set(sizes)), key=lambda x: -x[1])[:10]},
            "box_sqrt_area_original_px": quantiles(orig_side),
            f"box_sqrt_area_at_imgsz{args.imgsz}_px": quantiles(resized_side),
            "pct_boxes_area_lt_32x32_original": (100 * sum(a < SMALL_OBJECT_AREA for a in orig_area) / len(orig_area)) if orig_area else 0,
            f"pct_boxes_side_lt_8px_at_imgsz{args.imgsz}": (100 * sum(s < 8 for s in resized_side) / len(resized_side)) if resized_side else 0,
            f"pct_boxes_side_lt_16px_at_imgsz{args.imgsz}": (100 * sum(s < 16 for s in resized_side) / len(resized_side)) if resized_side else 0,
        }

    # ------------------------------------------------------------------
    # Duplicate / leakage analysis
    # ------------------------------------------------------------------
    print("\nSearching for exact duplicates ...")
    by_md5 = defaultdict(list)
    for r in records:
        by_md5[r["md5"]].append(r)
    exact_rows = []
    for group in by_md5.values():
        if len(group) > 1:
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    exact_rows.append({"type": "exact_md5", "set_a": group[a]["set"], "file_a": group[a]["rel"],
                                       "set_b": group[b]["set"], "file_b": group[b]["rel"], "distance": 0})

    print("Searching for near-duplicates (dHash) ...")
    hashes = np.array([r["dhash"] for r in records], dtype=np.uint64)
    near_rows = []
    min_dist_to_other_set = {}  # for histogram: external_test -> nearest image in a TRAINING set
    for i, r in enumerate(records):
        dists = hamming_matrix_row(hashes[i], hashes)
        for j in np.nonzero(dists <= args.near_dup_hamming)[0]:
            if j <= i:
                continue
            o = records[j]
            near_rows.append({"type": "near_dhash", "set_a": r["set"], "file_a": r["rel"],
                              "set_b": o["set"], "file_b": o["rel"], "distance": int(dists[j])})
        if r["set"] == "external_test":
            mask = np.array([o["set"].startswith("pdd_") or o["set"].startswith("p70_") for o in records])
            if mask.any():
                min_dist_to_other_set[r["rel"]] = int(dists[mask].min())

    print("Checking filename-based leakage heuristics ...")
    heuristic_rows = []
    by_prefix = defaultdict(list)
    for r in records:
        by_prefix[r["prefix"]].append(r)
    for prefix, group in by_prefix.items():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                A, B = group[a], group[b]
                if A["set"] == B["set"]:
                    continue
                if A["frame"] is None or B["frame"] is None:
                    continue
                if A["frame"] == B["frame"]:
                    kind = "same_frame_number_different_set"
                elif abs(A["frame"] - B["frame"]) <= args.frame_window:
                    kind = f"neighbouring_frame_within_{args.frame_window}"
                else:
                    continue
                heuristic_rows.append({"type": kind, "set_a": A["set"], "file_a": A["rel"],
                                       "set_b": B["set"], "file_b": B["rel"],
                                       "distance": abs(A["frame"] - B["frame"])})

    # crops of the same parent image ("05_01_0538_1", "_4", "_5") - inside external_test too
    crop_groups = defaultdict(list)
    for r in records:
        if r["crop"] is not None:
            crop_groups[(r["prefix"], r["frame"])].append(r)
    crop_rows = []
    for (prefix, frame), group in crop_groups.items():
        if len(group) > 1 or any(o["frame"] == frame and o["prefix"] == prefix and o["crop"] is None for o in records):
            for r in group:
                crop_rows.append({"type": "crop_of_same_parent", "set_a": r["set"], "file_a": r["rel"],
                                  "set_b": "", "file_b": f"parent={prefix}{frame:04d}", "distance": ""})

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    def write_csv(path, rows, fields=None):
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    per_image = [{k: v for k, v in r.items() if k != "dhash"} for r in records]
    write_csv(out_dir / "per_image.csv", per_image)
    write_csv(out_dir / "label_issues.csv", label_issue_rows)
    dup_rows = exact_rows + near_rows + heuristic_rows + crop_rows
    write_csv(out_dir / "duplicate_and_leakage_pairs.csv", dup_rows)
    (out_dir / "set_summaries.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Terminal report
    # ------------------------------------------------------------------
    lines = []
    P = lines.append
    P("=" * 70)
    P("PER-SET SUMMARY")
    P("=" * 70)
    for name, s in summaries.items():
        P(f"\n[{name}]")
        P(f"  images                  : {s['images']}")
        P(f"  boxes                   : {s['boxes']}  (mean {s['boxes_per_image_mean']:.2f}/img, "
          f"median {s['boxes_per_image_median']}, max {s['boxes_per_image_max']})")
        P(f"  class counts            : {s['class_counts']}")
        P(f"  missing label files     : {s['images_with_missing_label_file']}")
        P(f"  empty label files (bg)  : {s['images_with_empty_label_file(background)']}")
        P(f"  label issues            : {s['label_issues']}")
        P(f"  most common image sizes : {s['unique_image_sizes']}")
        P(f"  box sqrt(area) original : {s['box_sqrt_area_original_px']}")
        P(f"  box sqrt(area) @ {args.imgsz}    : {s[f'box_sqrt_area_at_imgsz{args.imgsz}_px']}")
        P(f"  % area < 32x32 (orig)   : {s['pct_boxes_area_lt_32x32_original']:.1f}")
        P(f"  % side < 8 px @ {args.imgsz}    : {s[f'pct_boxes_side_lt_8px_at_imgsz{args.imgsz}']:.1f}   "
          f"(below the finest YOLO stride - hard to learn)")
        P(f"  % side < 16 px @ {args.imgsz}   : {s[f'pct_boxes_side_lt_16px_at_imgsz{args.imgsz}']:.1f}")

    def pair_summary(rows, title):
        P("\n" + "=" * 70)
        P(title)
        P("=" * 70)
        if not rows:
            P("  none found")
            return
        counts = defaultdict(int)
        for r in rows:
            counts[tuple(sorted((r["set_a"], r["set_b"])))] += 1
        for (a, b), c in sorted(counts.items(), key=lambda x: -x[1]):
            P(f"  {a:<22} <-> {b:<22} {c}")

    pair_summary(exact_rows, "EXACT DUPLICATE FILES (identical bytes), by set pair")
    pair_summary(near_rows, f"NEAR-DUPLICATE IMAGES (dHash distance <= {args.near_dup_hamming}), by set pair")
    pair_summary([r for r in heuristic_rows],
                 "FILENAME HEURISTICS: same prefix, same/neighbouring frame number, different set (SUSPICIOUS, not proof)")

    P("\n" + "=" * 70)
    P("EXTERNAL TEST vs TRAINING DATA: nearest-image distance (dHash, 0 = identical, 64 = opposite)")
    P("=" * 70)
    if min_dist_to_other_set:
        vals = list(min_dist_to_other_set.values())
        buckets = [(0, 2), (3, 6), (7, 12), (13, 20), (21, 64)]
        for lo, hi in buckets:
            P(f"  distance {lo:>2}-{hi:<2}: {sum(lo <= v <= hi for v in vals)} of {len(vals)} test images")
        P("  (Small distances mean a test image has a very similar image in the training/70_percent data.)")
    else:
        P("  not computed (external_test or training sets missing)")

    crops_in_test = [r for r in crop_rows if r["set_a"] == "external_test"]
    P("\n" + "=" * 70)
    P("CROPS OF THE SAME PARENT IMAGE (names like 05_01_0538_4)")
    P("=" * 70)
    P(f"  images with a '_N' crop suffix: {len(crop_rows)}   (in external_test: {len(crops_in_test)})")
    for r in crop_rows[:15]:
        P(f"   {r['set_a']:<14}{r['file_a']}   {r['file_b']}")

    P("\nFiles written:")
    for name in ["config.json", "per_image.csv", "label_issues.csv", "duplicate_and_leakage_pairs.csv", "set_summaries.json", "audit_report.txt"]:
        P(f"  {out_dir / name}")
    report = "\n".join(lines)
    (out_dir / "audit_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
