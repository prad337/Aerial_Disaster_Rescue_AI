"""
phase2_analyze_small_objects.py  -  READ-ONLY Phase 2 analysis (no training, nothing in the dataset is touched).

Reads pdd.yaml -> pdd_yolo/images/{train,val}, and answers:
  A  Which images carry the small people, how concentrated/diverse they are.
  B  Which small-person boxes look questionable (geometry, contrast, nesting) and, if the existing
     best.pt is available, where the model disagrees with the labels (inference only, no training).
  C  Train/val sequence-overlap candidates, verified geometrically (ORB + RANSAC), with sensitivity
     to the frame-distance window.
  D  Whether a sequence-aware validation split exists WITHOUT losing training data, designed so that
     validation images were never seen by best.pt (see SPLIT DESIGN below); proposal manifests,
     native-resolution crop plan and oversampling arithmetic.
  E  Whether the training arguments planned for Phase 3 are supported by the INSTALLED Ultralytics.
  F  (opt-in --vram-probe) peak GPU memory of forward+backward passes at 640/960/1280, batch 4.
     The probe loads best.pt in memory only; it does not update or save any weights.

SPLIT DESIGN: best.pt already trained on the old train images, so any validation image that comes from
the old train folder is contaminated for a fine-tune of best.pt. Validation candidates are therefore
restricted to old-val images whose whole overlap group lies in old-val ("pure-val groups"). Everything else
(including old-val images that overlap with train) goes to the new train. Official test images are never used.

Outputs go to a NEW folder  audit_outputs/phase2_<timestamp>/ . Proposed splits are written as text
manifests only; no file is copied, moved or deleted.

Run (PowerShell, project folder, venv active):
    python phase2_analyze_small_objects.py
    python phase2_analyze_small_objects.py --vram-probe          # also measure GPU memory
    python phase2_analyze_small_objects.py --no-model            # skip best.pt inference
"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

PROJECT = Path(__file__).resolve().parent
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
SMALL_A, MED_A = 32 * 32, 96 * 96
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
LINES = []


def P(text=""):
    LINES.append(text)
    print(text, flush=True)


# ======================================================================
# Basics
# ======================================================================
def images_in(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def label_for(img):
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            c = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if c.exists():
                return c
            break
    c = img.with_suffix(".txt")
    return c if c.exists() else None


def frame_info(stem):
    import re
    m = list(re.finditer(r"\d{3,}", stem))
    if not m:
        return None, None
    m = m[-1]
    return stem[:m.start()].rstrip("_") or "_", int(m.group())


def size_class(area):
    return "small" if area < SMALL_A else ("medium" if area < MED_A else "large")


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def read_image(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def load_record(task):
    idx, split, path = task
    rec = {"idx": idx, "split": split, "path": path, "stem": path.stem, "rel": f"{split}/{path.name}"}
    data = path.read_bytes()
    rec["md5"] = hashlib.md5(data).hexdigest()
    with Image.open(path) as im:
        rec["w"], rec["h"] = im.size
        try:
            im.draft("L", (64, 64))
        except Exception:
            pass
        g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    v = 0
    for b in (g[:, 1:] > g[:, :-1]).flatten():
        v = (v << 1) | int(b)
    rec["dhash"] = np.uint64(v)
    rec["prefix"], rec["frame"] = frame_info(path.stem)
    lp = label_for(path)
    rec["label_missing"] = lp is None
    boxes = []
    if lp is not None:
        for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            try:
                _, xc, yc, bw, bh = map(float, t[:5])
            except ValueError:
                continue
            if bw <= 0 or bh <= 0:
                continue
            boxes.append(((xc - bw / 2) * rec["w"], (yc - bh / 2) * rec["h"], (xc + bw / 2) * rec["w"], (yc + bh / 2) * rec["h"]))
    rec["boxes"] = boxes
    return rec


def hamming(h, arr):
    return POP[np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8)].sum(axis=1)


def count_sizes(recs):
    c = Counter()
    for r in recs:
        for b in r["boxes"]:
            c[size_class((b[2] - b[0]) * (b[3] - b[1]))] += 1
    n = sum(c.values())
    return {"images": len(recs), "boxes": n, "small": c["small"], "medium": c["medium"], "large": c["large"],
            "small_pct": round(100 * c["small"] / n, 1) if n else 0}


# ======================================================================
# Pixel helpers: contrast, tiles, contact sheets
# ======================================================================
def box_contrast(gray, b):
    H, W = gray.shape
    x1, y1, x2, y2 = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return float("nan")
    bw, bh = x2 - x1, y2 - y1
    X1, Y1, X2, Y2 = max(0, x1 - bw), max(0, y1 - bh), min(W, x2 + bw), min(H, y2 + bh)
    patch = gray[Y1:Y2, X1:X2].astype(np.float32)
    mask = np.ones(patch.shape, bool)
    mask[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    ring = patch[mask]
    if ring.size < 8:
        return float("nan")
    inner = gray[y1:y2, x1:x2].astype(np.float32)
    return float(abs(inner.mean() - ring.mean()) / (ring.std() + 5.0))


def make_tile(img, box, gts, preds=None, caption="", out=200):
    H, W = img.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = int(max(100, 5 * max(box[2] - box[0], box[3] - box[1])))
    x1, y1 = int(min(max(0, cx - side / 2), max(0, W - side))), int(min(max(0, cy - side / 2), max(0, H - side)))
    x2, y2 = min(W, x1 + side), min(H, y1 + side)
    crop = img[y1:y2, x1:x2].copy()
    s = out / max(crop.shape[:2])
    tile = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((out + 16, out, 3), 25, np.uint8)
    canvas[16:16 + tile.shape[0], :tile.shape[1]] = tile
    for g in gts:
        cv2.rectangle(canvas, (int((g[0] - x1) * s), int((g[1] - y1) * s) + 16), (int((g[2] - x1) * s), int((g[3] - y1) * s) + 16), (0, 255, 0), 1)
    for p in preds or []:
        cv2.rectangle(canvas, (int((p[0] - x1) * s), int((p[1] - y1) * s) + 16), (int((p[2] - x1) * s), int((p[3] - y1) * s) + 16), (0, 0, 255), 1)
    cv2.putText(canvas, caption[:34], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_sheet(path, tiles, cols=8):
    if not tiles:
        return
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.full_like(tiles[0], 25))
        rows.append(np.hstack(row))
    ok, buf = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if ok:
        buf.tofile(str(path))


# ======================================================================
# Geometry verification (ORB + RANSAC homography)
# ======================================================================
class Features:
    def __init__(self, work=1024, limit=300):
        self.orb = cv2.ORB_create(nfeatures=2500)
        self.work, self.limit, self.cache, self.order = work, limit, {}, []

    def get(self, rec):
        key = rec["idx"]
        if key in self.cache:
            return self.cache[key]
        gray = read_image(rec["path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("unreadable")
        s = min(1.0, self.work / max(gray.shape))
        if s < 1:
            gray = cv2.resize(gray, (int(gray.shape[1] * s), int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
        kp, desc = self.orb.detectAndCompute(gray, None)
        item = {"pts": np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32), "desc": desc}
        self.cache[key] = item
        self.order.append(key)
        if len(self.order) > self.limit:
            self.cache.pop(self.order.pop(0), None)
        return item


BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def verify_pair(a, b, feats):
    out = {"status": "error", "inliers": 0, "ratio": 0.0, "scale": "", "overlap": ""}
    try:
        fa, fb = feats.get(a), feats.get(b)
        if fa["desc"] is None or fb["desc"] is None or len(fa["pts"]) < 12 or len(fb["pts"]) < 12:
            out["status"] = "too_few_features"
            return out
        good = [m[0] for m in BF.knnMatch(fa["desc"], fb["desc"], k=2) if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 12:
            out.update(status="no_match", inliers=len(good))
            return out
        src = np.float32([fa["pts"][m.queryIdx] for m in good])
        dst = np.float32([fb["pts"][m.trainIdx] for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            out["status"] = "no_match"
            return out
        inl = int(mask.sum())
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        scale = float(np.sqrt(abs(det)) / max(abs(H[2, 2]), 1e-9))
        quad = cv2.perspectiveTransform(np.float32([[[0, 0]], [[a["w"], 0]], [[a["w"], a["h"]]], [[0, a["h"]]]]), H).reshape(-1, 2)
        plausible = det > 0 and 0.25 <= scale <= 4.0 and cv2.isContourConvex(np.int32(quad))
        canvas = np.zeros((max(1, b["h"] // 4), max(1, b["w"] // 4)), np.uint8)
        cv2.fillConvexPoly(canvas, np.int32(quad / 4), 1)
        overlap = float(canvas.mean())
        out.update(inliers=inl, ratio=round(inl / len(good), 3), scale=round(scale, 3), overlap=round(overlap, 3))
        if plausible and inl >= 30 and out["ratio"] >= 0.25 and overlap >= 0.10:
            out["status"] = "verified_same_scene"
        elif inl >= 12:
            out["status"] = "weak_match"
        else:
            out["status"] = "no_match"
    except Exception as exc:
        out["status"] = f"error:{type(exc).__name__}"
    return out


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


# ======================================================================
# Model agreement (inference only)
# ======================================================================
def match_greedy(gts, preds, thr=0.5):
    """preds: list of (x1,y1,x2,y2,conf). Greedy by confidence. Returns matched gt indices, matched pred indices."""
    mg, mp = set(), set()
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i][4]):
        best, bj = thr, -1
        for gj, g in enumerate(gts):
            if gj in mg:
                continue
            v = iou(preds[pi][:4], g)
            if v >= best:
                best, bj = v, gj
        if bj >= 0:
            mg.add(bj)
            mp.add(pi)
    return mg, mp


def run_model(args, recs):
    from ultralytics import YOLO
    model = YOLO(str(args.model))
    preds = {}
    paths = [str(r["path"]) for r in recs]
    P(f"  running {args.model.name} on {len(paths)} images at imgsz={args.audit_imgsz}, conf>=0.25 (inference only) ...")
    for i, res in enumerate(model.predict(source=paths, imgsz=args.audit_imgsz, conf=0.25, iou=0.5, device=args.device,
                                          verbose=False, stream=True, max_det=1000, classes=[0])):
        b = res.boxes
        arr = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], axis=1) if len(b) else np.zeros((0, 5))
        preds[recs[i]["idx"]] = [tuple(map(float, row)) for row in arr]
        if (i + 1) % 100 == 0:
            print(f"   {i + 1}/{len(paths)}", flush=True)
    return preds


# ======================================================================
# Main
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default=str(PROJECT / "pdd.yaml"))
    ap.add_argument("--model", type=Path, default=PROJECT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt")
    ap.add_argument("--official", default=str(PROJECT / "Post-Disaster-Dataset-main"))
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--audit-imgsz", type=int, default=1280)
    ap.add_argument("--device", default="0")
    ap.add_argument("--window", type=int, default=10, help="frame-number window for neighbour candidates")
    ap.add_argument("--geo-budget", type=int, default=3000)
    ap.add_argument("--crop-size", type=int, default=960)
    ap.add_argument("--vram-probe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    out = PROJECT / "audit_outputs" / f"phase2_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "contact_sheets").mkdir()
    (out / "proposed_split").mkdir()
    P("=" * 72 + "\nPHASE 2 ANALYSIS (read-only)\n" + "=" * 72)
    P(f"Project: {PROJECT}\nOutput : {out}")

    if yaml is None or not Path(args.yaml).is_file():
        P("ERROR: pdd.yaml or PyYAML missing")
        sys.exit(1)
    cfg = yaml.safe_load(Path(args.yaml).read_text(encoding="utf-8"))
    root = Path(str(cfg["path"]))
    dirs = {"train": root / str(cfg["train"]), "val": root / str(cfg["val"])}
    for k, v in dirs.items():
        if not v.is_dir():
            P(f"ERROR: {k} folder from pdd.yaml not found: {v}")
            sys.exit(1)
        P(f"pdd.yaml {k}: {v}")

    tasks = []
    for split in ("train", "val"):
        for p in images_in(dirs[split]):
            tasks.append((len(tasks), split, p))
    P(f"\nLoading {len(tasks)} images and labels ...")
    with ThreadPoolExecutor(max_workers=4) as pool:
        recs = list(pool.map(load_record, tasks))
    train, val = [r for r in recs if r["split"] == "train"], [r for r in recs if r["split"] == "val"]
    P(f"  train {count_sizes(train)}\n  val   {count_sizes(val)}")
    dimension_counts = Counter("{}x{}".format(r["w"], r["h"]) for r in recs)
    P(f"  image dimensions: {dict(dimension_counts.most_common(6))}")
    summary = {"train": count_sizes(train), "val": count_sizes(val)}

    # official test exclusion check
    off = Path(args.official)
    test_dir = next((c for c in off.iterdir() if c.is_dir() and c.name.lower() == "test"), None) if off.is_dir() else None
    if test_dir:
        test_md5 = {hashlib.md5(p.read_bytes()).hexdigest() for p in images_in(test_dir)}
        hit = sum(1 for r in recs if r["md5"] in test_md5)
        P(f"  byte-identical to official TEST images: {hit} (must be 0)")
        summary["official_test_identical"] = hit

    # ==================================================================
    # A. Small-object image analysis
    # ==================================================================
    P("\n" + "=" * 72 + "\nA. SMALL-OBJECT IMAGE ANALYSIS\n" + "=" * 72)
    box_rows = []
    for r in recs:
        for j, b in enumerate(r["boxes"]):
            w, h = b[2] - b[0], b[3] - b[1]
            area = w * h
            box_rows.append({"rec": r["idx"], "split": r["split"], "file": r["path"].name, "j": j, "x1": round(b[0], 1), "y1": round(b[1], 1), "x2": round(b[2], 1), "y2": round(b[3], 1),
                             "w": round(w, 1), "h": round(h, 1), "area": round(area, 1), "size": size_class(area), "aspect_h_over_w": round(h / w, 2),
                             "touches_border": b[0] <= 1 or b[1] <= 1 or b[2] >= r["w"] - 1 or b[3] >= r["h"] - 1, "flags": []})
    small = [b for b in box_rows if b["size"] == "small"]
    by_img = defaultdict(list)
    for b in small:
        by_img[b["rec"]].append(b)
    imgs_with_small = len(by_img)
    counts = sorted((len(v) for v in by_img.values()), reverse=True)
    P(f"  small boxes: {len(small)} ({sum(b['split'] == 'train' for b in small)} train / {sum(b['split'] == 'val' for b in small)} val) in {imgs_with_small} of {len(recs)} images")
    if counts:
        top10 = sum(counts[:10])
        P(f"  concentration: top 10 images hold {top10} small boxes ({100 * top10 / len(small):.0f}%); median small boxes per small-containing image {statistics.median(counts)}; max {counts[0]}")
    prefix_small = Counter(recs[b["rec"]]["prefix"] for b in small)
    P(f"  distinct filename sequences (prefix) holding small boxes: {len(prefix_small)}; top: {prefix_small.most_common(6)}")
    only_small = sum(1 for i, v in by_img.items() if len(v) == len(recs[i]["boxes"]))
    P(f"  small-containing images where EVERY person is small: {only_small}; mixed-size images: {imgs_with_small - only_small}")
    big_img = sum(1 for r in recs if max(r["w"], r["h"]) > 960)
    P(f"  images larger than 960 px on the long side: {big_img}/{len(recs)}")
    for z in (640, 960, 1280):
        eff = [math.sqrt(b["area"]) * z / max(recs[b["rec"]]["w"], recs[b["rec"]]["h"]) for b in box_rows]
        smalls = [math.sqrt(b["area"]) * z / max(recs[b["rec"]]["w"], recs[b["rec"]]["h"]) for b in small]
        P(f"  imgsz {z}: all persons median side {np.median(eff):.1f}px, {100 * np.mean([e < 16 for e in eff]):.1f}% < 16px; "
          f"original-small persons median {np.median(smalls) if smalls else 0:.1f}px, {100 * np.mean([e < 8 for e in smalls]) if smalls else 0:.0f}% < 8px")
        summary[f"effective_size_{z}"] = {"all_median": round(float(np.median(eff)), 1), "all_pct_lt16": round(100 * float(np.mean([e < 16 for e in eff])), 1)}

    # ==================================================================
    # B. Annotation quality
    # ==================================================================
    P("\n" + "=" * 72 + "\nB. ANNOTATION-QUALITY CONCERNS (heuristic flags, not proof)\n" + "=" * 72)
    mid_large_aspect = [b["aspect_h_over_w"] for b in box_rows if b["size"] != "small"]
    lo, hi = (np.percentile(mid_large_aspect, 1), np.percentile(mid_large_aspect, 99)) if mid_large_aspect else (0.2, 8)
    P(f"  aspect (h/w) of medium+large boxes: p01 {lo:.2f}, median {np.median(mid_large_aspect) if mid_large_aspect else 0:.2f}, p99 {hi:.2f}; "
      f"small boxes median {np.median([b['aspect_h_over_w'] for b in small]) if small else 0:.2f}")
    for r in recs:  # nested / overlapping duplicates inside an image
        sm = [b for b in box_rows if b["rec"] == r["idx"]]
        for a in range(len(sm)):
            for c in range(a + 1, len(sm)):
                A, C = sm[a], sm[c]
                ba, bc = (A["x1"], A["y1"], A["x2"], A["y2"]), (C["x1"], C["y1"], C["x2"], C["y2"])
                ov = iou(ba, bc)
                inter = max(0, min(ba[2], bc[2]) - max(ba[0], bc[0])) * max(0, min(ba[3], bc[3]) - max(ba[1], bc[1]))
                smaller = min(A["area"], C["area"])
                if ov > 0.5:
                    A["flags"].append("overlap_iou>0.5")
                    C["flags"].append("overlap_iou>0.5")
                elif smaller > 0 and inter / smaller > 0.8 and max(A["area"], C["area"]) > 2 * smaller:
                    (A if A["area"] < C["area"] else C)["flags"].append("nested_in_larger_box")
    contrasts = []
    for i in sorted(by_img):
        gray = read_image(recs[i]["path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        for b in by_img[i]:
            b["contrast"] = round(box_contrast(gray, (b["x1"], b["y1"], b["x2"], b["y2"])), 3)
            contrasts.append(b["contrast"])
    cthr = float(np.nanpercentile(contrasts, 10)) if contrasts else 0.0
    for b in small:
        if not (lo <= b["aspect_h_over_w"] <= hi):
            b["flags"].append("aspect_outside_medium_large_p01-p99")
        if b.get("contrast", 1) <= cthr:
            b["flags"].append("low_contrast_bottom10pct")
        if b["touches_border"]:
            b["flags"].append("touches_border")
    P(f"  small boxes contrast score (|inside-ring|/ring std): p10 {cthr:.2f}, median {np.nanmedian(contrasts) if contrasts else 0:.2f}")
    fl = Counter(f for b in small for f in set(b["flags"]))
    P(f"  heuristic flags on small boxes: {dict(fl)}; small boxes with >=1 flag: {sum(1 for b in small if b['flags'])}/{len(small)}")
    empty_labels = [r["path"].name for r in recs if not r["boxes"] and not r["label_missing"]]
    P(f"  empty-label images: {empty_labels}")

    # model agreement
    preds = {}
    if not args.no_model and args.model.is_file():
        try:
            preds = run_model(args, recs)
        except Exception as exc:
            P(f"  [model agreement skipped: {type(exc).__name__}: {exc}]")
    elif not args.no_model:
        P(f"  [best.pt not found at {args.model}; model agreement skipped]")
    if preds:
        agg = defaultdict(lambda: [0, 0])
        unl = []
        for r in recs:
            pr = preds.get(r["idx"], [])
            mg, mp = match_greedy(r["boxes"], pr)
            for j, g in enumerate(r["boxes"]):
                key = (r["split"], size_class((g[2] - g[0]) * (g[3] - g[1])))
                agg[key][1] += 1
                agg[key][0] += j in mg
            for bb in box_rows:
                if bb["rec"] == r["idx"]:
                    bb["model_detected"] = bb["j"] in mg
            for pi, p in enumerate(pr):
                if p[4] >= 0.5 and (not r["boxes"] or max(iou(p[:4], g) for g in r["boxes"]) < 0.1):
                    unl.append((r["idx"], p))
        P(f"  best.pt recall at conf 0.25 / IoU 0.5 / imgsz {args.audit_imgsz} (95% Wilson CI):")
        for split in ("train", "val"):
            for sz in ("small", "medium", "large"):
                k, n = agg[(split, sz)]
                if n:
                    P(f"     {split:<5} {sz:<7} {k}/{n} = {100 * k / n:.1f}%  CI {wilson(k, n)}")
        unl_by_img = Counter(i for i, _ in unl)
        P(f"  confident (>=0.5) predictions with no label nearby: {len(unl)} in {len(unl_by_img)} images "
          f"({sum(1 for i in unl_by_img if recs[i]['split'] == 'train')} train / {sum(1 for i in unl_by_img if recs[i]['split'] == 'val')} val images)")
        P("  NOTE: best.pt trained on the train images, so train misses are real label/hardness signals and train 'extra' detections suggest missing labels; both need visual confirmation in the contact sheets.")
        summary["model_unlabeled_confident"] = {"predictions": len(unl), "images": len(unl_by_img)}
        tiles = []
        for i, p in sorted(unl, key=lambda t: -t[1][4])[:40]:
            img = read_image(recs[i]["path"])
            tiles.append(make_tile(img, p[:4], recs[i]["boxes"], [p[:4]], f"{recs[i]['path'].name[:18]} c={p[4]:.2f}"))
        save_sheet(out / "contact_sheets" / "model_confident_but_unlabeled.jpg", tiles)
        tiles = []
        missed = [b for b in small if b.get("model_detected") is False and b["split"] == "train"]
        for b in rng.sample(missed, min(40, len(missed))):
            img = read_image(recs[b["rec"]]["path"])
            tiles.append(make_tile(img, (b["x1"], b["y1"], b["x2"], b["y2"]), recs[b["rec"]]["boxes"], [], f"{b['file'][:20]} MISSED"))
        save_sheet(out / "contact_sheets" / "train_small_boxes_missed_by_model.jpg", tiles)
    # sheets that need no model
    for name, pool in (("small_boxes_random_sample", small), ("small_boxes_flagged_low_contrast_or_nested", [b for b in small if any(f != "touches_border" for f in b["flags"])])):
        tiles = []
        for b in rng.sample(pool, min(48, len(pool))):
            img = read_image(recs[b["rec"]]["path"])
            tiles.append(make_tile(img, (b["x1"], b["y1"], b["x2"], b["y2"]), recs[b["rec"]]["boxes"], [], f"{b['file'][:18]} {','.join(f[:6] for f in b['flags'])}"))
        save_sheet(out / "contact_sheets" / f"{name}.jpg", tiles)
    P(f"  contact sheets written to {out / 'contact_sheets'} (green = labels, red = model predictions). Please look at them.")

    # ==================================================================
    # C. Sequence overlap (all pooled images)
    # ==================================================================
    P("\n" + "=" * 72 + "\nC. TRAIN/VAL OVERLAP CANDIDATES AND GEOMETRIC VERIFICATION\n" + "=" * 72)
    n = len(recs)
    hashes = np.array([r["dhash"] for r in recs], dtype=np.uint64)
    dpairs = {}
    for i in range(n):
        d = hamming(hashes[i], hashes)
        for j in np.nonzero(d <= 10)[0]:
            if j > i:
                dpairs[(i, int(j))] = int(d[j])
    by_prefix = defaultdict(list)
    for r in recs:
        if r["frame"] is not None:
            by_prefix[r["prefix"]].append(r)

    def frame_pairs(window):
        out_p = {}
        for grp in by_prefix.values():
            for a in range(len(grp)):
                for b in range(a + 1, len(grp)):
                    if abs(grp[a]["frame"] - grp[b]["frame"]) <= window:
                        out_p[(grp[a]["idx"], grp[b]["idx"])] = abs(grp[a]["frame"] - grp[b]["frame"])
        return out_p
    fp = frame_pairs(args.window)
    cross = lambda pr: recs[pr[0]]["split"] != recs[pr[1]]["split"]
    P(f"  dHash<=6 train-val pairs: {sum(1 for k, v in dpairs.items() if v <= 6 and cross(k))}   (Phase 1 reported 10)")
    P(f"  frame-neighbour train-val pairs (window {args.window}): {sum(1 for k in fp if cross(k))}; unique val images: "
      f"{len({k[0] if recs[k[0]]['split'] == 'val' else k[1] for k in fp if cross(k)})}   (Phase 1 reported 147 / 51)")
    P("  sensitivity to the frame window (unique val images that have a train neighbour, filename only):")
    for w in (2, 5, 10, 25, 50, 100):
        pw = frame_pairs(w)
        uv = {k[0] if recs[k[0]]["split"] == "val" else k[1] for k in pw if cross(k)}
        P(f"     window {w:>3}: {len(uv)} / {len(val)} val images ({100 * len(uv) / max(1, len(val)):.0f}%)")
    seq_rows = []
    for pre, grp in sorted(by_prefix.items(), key=lambda kv: -len(kv[1])):
        fr = sorted({g["frame"] for g in grp})
        gaps = Counter(b - a for a, b in zip(fr, fr[1:]))
        seq_rows.append({"prefix": pre, "images": len(grp), "train": sum(g["split"] == "train" for g in grp), "val": sum(g["split"] == "val" for g in grp),
                         "frame_min": fr[0], "frame_max": fr[-1], "common_gaps": str(gaps.most_common(3))})
    P(f"  filename sequences (prefix groups): {len(seq_rows)}; present in BOTH train and val: {sum(1 for r in seq_rows if r['train'] and r['val'])}; "
      f"top: {[(r['prefix'], r['images']) for r in seq_rows[:5]]}")

    cand = {}
    for k, v in dpairs.items():
        cand[k] = {"dhash": v, "frame_gap": ""}
    for k, v in fp.items():
        cand.setdefault(k, {"dhash": "", "frame_gap": v})["frame_gap"] = v
    order = sorted(cand, key=lambda k: (0 if cross(k) else 1, 0 if cand[k]["dhash"] != "" and cand[k]["dhash"] <= 6 else 1, k))
    queue = order[: args.geo_budget]
    P(f"  candidate pairs {len(cand)}; verifying {len(queue)} geometrically (budget {args.geo_budget}); unverified: {len(cand) - len(queue)}")
    feats = Features()
    queue.sort(key=lambda k: k[0])
    pair_rows = []
    for t, k in enumerate(queue, 1):
        res = verify_pair(recs[k[0]], recs[k[1]], feats)
        cand[k]["geo"] = res
        pair_rows.append({"file_a": recs[k[0]]["rel"], "file_b": recs[k[1]]["rel"], "cross_split": cross(k), "dhash": cand[k]["dhash"], "frame_gap": cand[k]["frame_gap"],
                          "geometry": res["status"], "inliers": res["inliers"], "inlier_ratio": res["ratio"], "scale": res["scale"], "overlap_of_b": res["overlap"]})
        if t % 200 == 0:
            print(f"   verified {t}/{len(queue)}", flush=True)
    with open(out / "overlap_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()) if pair_rows else ["none"])
        w.writeheader()
        w.writerows(pair_rows)
    ver = {k for k in queue if cand[k]["geo"]["status"] == "verified_same_scene"}
    vcross = [k for k in ver if cross(k)]
    cand_cross = [k for k in cand if cross(k)]
    P(f"  cross-split candidates: {len(cand_cross)}; geometrically VERIFIED same-scene: {len(vcross)}")
    P(f"  unique val images with a verified train partner: {len({k[0] if recs[k[0]]['split'] == 'val' else k[1] for k in vcross})}/{len(val)}; "
      f"unique train images involved: {len({k[0] if recs[k[0]]['split'] == 'train' else k[1] for k in vcross})}")
    for lab, sel in (("dHash<=6", [k for k in cand_cross if cand[k]['dhash'] != '' and cand[k]['dhash'] <= 6]), ("frame-neighbour", [k for k in cand_cross if cand[k]['frame_gap'] != ''])):
        tested = [k for k in sel if "geo" in cand[k]]
        v = sum(1 for k in tested if cand[k]["geo"]["status"] == "verified_same_scene")
        P(f"     {lab}: {len(sel)} pairs, {len(tested)} tested, {v} verified ({100 * v / max(1, len(tested)):.0f}%)")
    P("  Interpretation: filename/hash candidates that fail geometry stay UNCONFIRMED; verified pairs show the same ground area in both splits.")
    summary["overlap"] = {"cross_candidates": len(cand_cross), "verified_cross": len(vcross)}

    # ==================================================================
    # D. Groups, split proposals, crop plan, oversampling arithmetic
    # ==================================================================
    P("\n" + "=" * 72 + "\nD. SEQUENCE-AWARE SPLIT, CROP PLAN AND SMALL-PERSON EXPOSURE\n" + "=" * 72)

    def build_groups(edges):
        d = DSU(n)
        for a, b in edges:
            d.union(a, b)
        comp = defaultdict(list)
        for i in range(n):
            comp[d.find(i)].append(i)
        return list(comp.values())
    s_edges = set(ver) | {k for k, v in dpairs.items() if v <= 6} | set(fp)
    v_edges = set(ver)
    results = {}
    for name, edges in (("S_conservative(verified+dHash<=6+frame-neighbours)", s_edges), ("V_verified_only", v_edges)):
        comps = build_groups(edges)
        sizes = sorted((len(c) for c in comps), reverse=True)
        pure_val = [c for c in comps if all(recs[i]["split"] == "val" for i in c)]
        mixed = [c for c in comps if any(recs[i]["split"] == "val" for i in c) and any(recs[i]["split"] == "train" for i in c)]
        val_imgs = [recs[i] for c in pure_val for i in c]
        train_imgs = [r for r in recs if r not in val_imgs]
        results[name] = {"comps": comps, "val": val_imgs, "train": train_imgs}
        P(f"\n  Graph {name}: {len(comps)} groups, largest {sizes[0]}, singletons {sum(1 for s in sizes if s == 1)}, mixed train/val groups {len(mixed)}")
        P(f"    OPTION A (val = pure-val groups, never seen by best.pt): val {count_sizes(val_imgs)}")
        P(f"                                                  train {count_sizes(train_imgs)}")
    P("\n  OPTION B (train unchanged = old train; val = old val minus images linked to ANY train image by graph S):")
    s_comps = results["S_conservative(verified+dHash<=6+frame-neighbours)"]["comps"]
    linked = set()
    for c in s_comps:
        if any(recs[i]["split"] == "train" for i in c):
            linked.update(i for i in c if recs[i]["split"] == "val")
    b_val = [r for r in val if r["idx"] not in linked]
    P(f"    val {count_sizes(b_val)}   train {count_sizes(train)}   (val images dropped: {len(val) - len(b_val)})")
    a = results["S_conservative(verified+dHash<=6+frame-neighbours)"]
    old_train_gain = [r for r in a["train"] if r["split"] == "val"]
    P(f"  Option A moves {len(old_train_gain)} old-val images (unseen by best.pt) into train, adding {count_sizes(old_train_gain)['boxes']} boxes "
      f"({count_sizes(old_train_gain)['small']} small).")
    P(f"  Small-box budget: only {len(small)} small boxes exist in total; any val subset removes them from training.")
    summary["option_A_S"] = {"train": count_sizes(a["train"]), "val": count_sizes(a["val"])}
    summary["option_B"] = {"train": count_sizes(train), "val": count_sizes(b_val)}

    def write_manifest(name, items):
        (out / "proposed_split" / name).write_text("\n".join(str(r["path"]).replace("\\", "/") for r in items) + "\n", encoding="utf-8")
    write_manifest("optionA_train.txt", a["train"])
    write_manifest("optionA_val.txt", a["val"])
    write_manifest("optionB_val.txt", b_val)
    gid = {}
    for gi, c in enumerate(sorted(s_comps, key=len, reverse=True)):
        for i in c:
            gid[i] = f"G{gi:04d}"
    with open(out / "groups_S.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "old_split", "group_S", "optionA_assignment"])
        a_val_ids = {r["idx"] for r in a["val"]}
        for r in recs:
            w.writerow([r["rel"], r["split"], gid[r["idx"]], "val" if r["idx"] in a_val_ids else "train"])

    # crop plan (native resolution crops around small people), train side of option A
    P(f"\n  CROP PLAN: {args.crop_size}px native-resolution windows (no resizing) around small people, from Option A train images only")
    ok_small = {i: [b for b in v if not any(f in ("low_contrast_bottom10pct", "nested_in_larger_box", "overlap_iou>0.5") for f in b["flags"])] for i, v in by_img.items()}
    crops, kept_boxes, dropped = [], Counter(), 0
    a_train_ids = {r["idx"] for r in a["train"]}
    for i, sb in ok_small.items():
        r = recs[i]
        if i not in a_train_ids or not sb or max(r["w"], r["h"]) <= args.crop_size:
            continue
        cw, ch = min(args.crop_size, r["w"]), min(args.crop_size, r["h"])
        covered = set()
        for b in sorted(sb, key=lambda x: (x["x1"], x["y1"])):
            if b["j"] in covered or len([c for c in crops if c[0] == i]) >= 2:
                continue
            cx, cy = (b["x1"] + b["x2"]) / 2 + rng.uniform(-cw * 0.2, cw * 0.2), (b["y1"] + b["y2"]) / 2 + rng.uniform(-ch * 0.2, ch * 0.2)
            x0, y0 = int(min(max(0, cx - cw / 2), r["w"] - cw)), int(min(max(0, cy - ch / 2), r["h"] - ch))
            inside = []
            for bb in box_rows:
                if bb["rec"] != i:
                    continue
                ix1, iy1, ix2, iy2 = max(bb["x1"], x0), max(bb["y1"], y0), min(bb["x2"], x0 + cw), min(bb["y2"], y0 + ch)
                vis = max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(bb["area"], 1e-9)
                if vis >= 0.5:
                    inside.append(bb)
                    if bb["size"] == "small":
                        covered.add(bb["j"])
                elif vis > 0:
                    dropped += 1
            crops.append((i, x0, y0, cw, ch, inside))
            for bb in inside:
                kept_boxes[bb["size"]] += 1
    tot = sum(kept_boxes.values())
    P(f"    windows: {len(crops)} from {len({c[0] for c in crops})} images; boxes inside: {dict(kept_boxes)} "
      f"(small share {100 * kept_boxes['small'] / tot:.0f}%)" if tot else "    windows: 0 (images are not larger than the crop size, or no clean small boxes)")
    P(f"    partially visible boxes (<50% inside) that would be dropped from windows: {dropped}  (they become unlabelled people at the window edge; keep this count in mind)")
    with open(out / "crop_plan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "x0", "y0", "w", "h", "boxes", "small_boxes"])
        for i, x0, y0, cw, ch, inside in crops:
            w.writerow([recs[i]["path"].name, x0, y0, cw, ch, len(inside), sum(b["size"] == "small" for b in inside)])
    summary["crop_plan"] = {"windows": len(crops), "boxes": dict(kept_boxes), "dropped_partial": dropped}

    # oversampling arithmetic (no files written)
    P("\n  OVERSAMPLING ARITHMETIC (repeat images that have >=1 clean small box; Option A train):")
    a_small_imgs = [i for i in ok_small if ok_small[i] and i in a_train_ids]
    base = count_sizes(a["train"])
    for rep in (2, 3):
        extra_imgs = len(a_small_imgs) * (rep - 1)
        extra_small = sum(len(ok_small[i]) for i in a_small_imgs) * (rep - 1)
        n_img, n_small = base["images"] + extra_imgs, base["small"] + extra_small
        P(f"    x{rep}: images {base['images']} -> {n_img} (+{100 * extra_imgs / base['images']:.0f}%); small boxes {base['small']} -> {n_small}; "
          f"{len(a_small_imgs)} distinct images carry all extra small people (diversity does not increase)")

    # ==================================================================
    # E. Ultralytics argument check
    # ==================================================================
    P("\n" + "=" * 72 + "\nE. INSTALLED ULTRALYTICS ARGUMENT CHECK\n" + "=" * 72)
    planned = {"imgsz": 960, "epochs": 40, "patience": 15, "batch": 4, "nbs": 16, "optimizer": "AdamW", "lr0": 0.0005, "lrf": 0.1, "warmup_epochs": 1.0,
               "warmup_bias_lr": 0.0, "cos_lr": False, "close_mosaic": 8, "mosaic": 1.0, "mixup": 0.0, "scale": 0.5, "fliplr": 0.5, "flipud": 0.0,
               "degrees": 0.0, "freeze": None, "seed": 0, "deterministic": True, "amp": True, "workers": 2, "cache": "ram", "multi_scale": 0.0, "plots": True}
    try:
        import ultralytics
        from ultralytics.cfg import DEFAULT_CFG_DICT
        P(f"  installed ultralytics {ultralytics.__version__}")
        bad = [k for k in planned if k not in DEFAULT_CFG_DICT]
        P(f"  planned argument names unsupported by this install: {bad or 'none'}")
        P("  defaults of interest: " + ", ".join(f"{k}={DEFAULT_CFG_DICT.get(k)}" for k in ("optimizer", "lr0", "lrf", "nbs", "warmup_bias_lr", "warmup_epochs", "close_mosaic", "mosaic", "mixup", "scale", "batch", "workers")))
        summary["ultralytics"] = {"version": ultralytics.__version__, "unsupported": bad}
    except Exception as exc:
        P(f"  [could not import ultralytics: {type(exc).__name__}: {exc}]")

    # ==================================================================
    # F. VRAM probe (opt-in)
    # ==================================================================
    if args.vram_probe:
        P("\n" + "=" * 72 + "\nF. VRAM PROBE (forward+backward, no weight update, nothing saved)\n" + "=" * 72)
        try:
            import torch
            from ultralytics import YOLO

            def tensors(o):
                if isinstance(o, torch.Tensor):
                    yield o
                elif isinstance(o, dict):
                    for v in o.values():
                        yield from tensors(v)
                elif isinstance(o, (list, tuple)):
                    for v in o:
                        yield from tensors(v)
            dev = torch.device("cuda:0")
            free, total = torch.cuda.mem_get_info(dev)
            P(f"  GPU: {torch.cuda.get_device_name(0)}; total {total / 2**20:.0f} MiB, free now {free / 2**20:.0f} MiB (Windows/other apps reserve part of the 6 GB)")
            probe = {}
            for size, batch in ((640, 4), (960, 4), (1280, 4), (1280, 2)):
                net = YOLO(str(args.model)).model.to(dev).float().train()
                for p_ in net.parameters():
                    p_.requires_grad_(True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    for _ in range(3):
                        x = torch.rand(batch, 3, size, size, device=dev)
                        with torch.autocast("cuda", dtype=torch.float16):
                            o = net(x)
                            loss = sum(t.float().mean() for t in tensors(o))
                        loss.backward()
                        net.zero_grad(set_to_none=True)
                    peak = torch.cuda.max_memory_allocated() / 2**20
                    probe[f"{size}x{batch}"] = round(peak)
                    P(f"  imgsz {size} batch {batch}: peak allocated {peak:.0f} MiB (activations+grads; loss assigner and CUDA context add a few hundred MiB)")
                except torch.cuda.OutOfMemoryError:
                    probe[f"{size}x{batch}"] = "OOM"
                    P(f"  imgsz {size} batch {batch}: OUT OF MEMORY")
                del net
                torch.cuda.empty_cache()
            summary["vram_probe_MiB"] = probe
        except Exception as exc:
            P(f"  [VRAM probe failed: {type(exc).__name__}: {exc}]")
    else:
        P("\n  (VRAM probe not requested; add --vram-probe to measure 640/960/1280 at batch 4)")

    # ==================================================================
    # Per-image table + outputs
    # ==================================================================
    with open(out / "small_boxes.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["split", "file", "j", "x1", "y1", "x2", "y2", "w", "h", "area", "aspect_h_over_w", "contrast", "touches_border", "model_detected", "flags"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for b in small:
            row = dict(b)
            row["flags"] = ";".join(b["flags"])
            w.writerow(row)
    with open(out / "images_small_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "old_split", "group_S", "optionA", "persons", "small", "small_clean", "small_flagged", "width", "height"])
        for r in recs:
            sm = by_img.get(r["idx"], [])
            w.writerow([r["rel"], r["split"], gid[r["idx"]], "val" if r["idx"] in a_val_ids else "train", len(r["boxes"]), len(sm), len(ok_small.get(r["idx"], [])),
                        sum(1 for b in sm if b["flags"]), r["w"], r["h"]])
    (out / "phase2_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "phase2_report.txt").write_text("\n".join(LINES), encoding="utf-8")
    P(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
