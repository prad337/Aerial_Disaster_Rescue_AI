"""
audit_post_disaster_dataset.py  -  READ-ONLY audit of Post-Disaster-Dataset-main

NOTHING in the dataset is modified, moved, renamed or deleted. Source files are only
opened for reading. All output goes to a NEW folder:
    audit_outputs/post_disaster_audit_<timestamp>/
A before/after snapshot of the dataset folder (file count, total bytes, newest mtime)
is compared at the end as a basic integrity check. This is not a cryptographic proof
that no file contents changed; the script itself only opens source files for reading.

EVIDENCE TIERS used for every cross-split pair (highest tier wins):
  1 CONFIRMED_EXACT_DUPLICATE   identical file bytes (MD5)
  2 STRONG_SCENE_OVERLAP        ORB feature matching + RANSAC homography verifies that the two
                                images show the same ground area (adjacent frame, shifted view,
                                crop or zoom), with a geometrically plausible transform
  3 SIMILARITY_CANDIDATE        perceptual hash / colour similarity / weak geometry, NOT verified
  4 FILENAME_FRAME_SUSPICION    only names/frame numbers suggest a relation, NOT verified
Filenames or perceptual similarity alone are never reported as confirmed leakage.

Steps
  A  structure, counts, missing/empty labels, persons per split
  B  image + annotation quality (YOLO validity, zero-area/duplicate boxes, size classes)
  C  cross-split leakage (exact, perceptual, geometric, filename/sequence)
  D  source attribution against the 70_percent dataset and other local sources
  E  split independence, per-image exposure, group file for a future group-wise split

Run (PowerShell, project folder, venv active):
    python audit_post_disaster_dataset.py
Options:
    --dataset "C:\\path\\to\\Post-Disaster-Dataset-main"
    --source NAME=PATH            extra reference source of images (repeatable)
    --max-geo-pairs 4000          geometric verifications between splits
    --ref-geo-pairs 1500          geometric verifications against reference sources
    --frame-window 10             frame-number distance counted as "neighbouring"
    --workers 4  --seed 42
Needs: numpy, opencv-python (installed with ultralytics), Pillow.
"""

import argparse
import bisect
import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image
except ImportError as exc:  # clear message instead of a stack trace
    print(f"Missing dependency: {exc}. Activate .venv_win (ultralytics installs numpy/opencv/Pillow).")
    sys.exit(1)

PROJECT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
SMALL_AREA, MEDIUM_AREA = 32 * 32, 96 * 96          # COCO-style size classes, original pixels
TIER_NAMES = {1: "CONFIRMED_EXACT_DUPLICATE", 2: "STRONG_SCENE_OVERLAP", 3: "SIMILARITY_CANDIDATE", 4: "FILENAME_FRAME_SUSPICION"}
SPLIT_ALIASES = {"train": ["train", "training"], "validate": ["validate", "val", "valid", "validation"], "test": ["test", "testing"]}

P_SEQ_FRAME = re.compile(r"^(?P<seq>[A-Za-z0-9]+?)_frame(?P<frame>\d+)$")
P_ROBOFLOW = re.compile(r"^(?P<base>.+?)_(?:jpg|jpeg|png|bmp)\.rf\.(?P<hash>[0-9a-fA-F]{20,40})$")
DIGITS = re.compile(r"\d{3,}")


# ======================================================================
# Output helpers (writes are only possible inside the new audit folder)
# ======================================================================
class Out:
    def __init__(self, root):
        self.root = root.resolve()
        self.lines = []

    def path(self, name):
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root):
            raise RuntimeError(f"Refusing to write outside the audit folder: {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def csv(self, name, rows, fields=None):
        p = self.path(name)
        if not rows:
            p.write_text("", encoding="utf-8")
            return p
        if fields is None:
            fields = []
            for r in rows:
                for k in r:
                    if k not in fields:
                        fields.append(k)
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        return p

    def json(self, name, obj):
        self.path(name).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

    def image(self, name, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            buf.tofile(str(self.path(name)))

    def P(self, text=""):
        self.lines.append(text)
        print(text, flush=True)


def progress(label, i, n, step=None):
    step = step or max(1, n // 20)
    if i == n or i % step == 0:
        print(f"   {label}: {i}/{n}", flush=True)


def snapshot(root):
    """(file count, total bytes, newest mtime) of a folder tree - used to prove read-only behaviour."""
    count = total = 0
    newest = 0.0
    for dirpath, _, files in os.walk(root):
        for fn in files:
            try:
                st = os.stat(os.path.join(dirpath, fn))
            except OSError:
                continue
            count += 1
            total += st.st_size
            newest = max(newest, st.st_mtime)
    return count, total, newest


# ======================================================================
# Discovery
# ======================================================================
def find_child(root, names):
    kids = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    for n in names:
        if n in kids:
            return kids[n]
    return None


def list_images(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def discover_main_sets(dataset):
    """Only the three official splits are evaluation sets. Auxiliary folders are NOT splits."""
    sets = {}
    for split, aliases in SPLIT_ALIASES.items():
        d = find_child(dataset, aliases)
        if d is not None:
            sets[split] = d
    return sets


def discover_references(args, dataset):
    """Find comparison sources, reporting missing assumed paths instead of silently skipping them."""
    refs = {}
    checks = []

    p70_root = Path(args.p70_root).expanduser() if args.p70_root else PROJECT / "dataset" / "70_percent"
    if p70_root.is_dir():
        image_dirs = sorted(d for d in p70_root.rglob("images") if d.is_dir())
        # Also accept a directory that is itself an image folder.
        if not image_dirs and any(p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in p70_root.iterdir()):
            image_dirs = [p70_root]
        for i, d in enumerate(image_dirs, 1):
            key = "ref_p70_" + re.sub(r"\W+", "_", d.parent.name.lower()).strip("_")
            if key in refs:
                key += f"_{i}"
            refs[key] = d
        checks.append(("70_percent", str(p70_root), bool(image_dirs), f"{len(image_dirs)} image folder(s)"))
    else:
        checks.append(("70_percent", str(p70_root), False, "PATH NOT FOUND"))

    pdd_root = Path(args.pdd_reference_root).expanduser() if args.pdd_reference_root else PROJECT / "pdd_yolo"
    pdd_candidates = {
        "ref_pdd_yolo_train": pdd_root / "images" / "train",
        "ref_pdd_yolo_val": pdd_root / "images" / "val",
    }
    found_pdd = 0
    for name, path in pdd_candidates.items():
        if path.is_dir():
            refs[name] = path
            found_pdd += 1
    checks.append(("pdd_yolo reference", str(pdd_root), found_pdd > 0, f"{found_pdd}/2 expected image folders found"))

    ext_root = Path(args.external_reference_root).expanduser() if args.external_reference_root else PROJECT / "external_eval" / "images"
    if ext_root.is_dir():
        refs["ref_external_eval"] = ext_root
        checks.append(("external_eval reference", str(ext_root), True, "found"))
    else:
        checks.append(("external_eval reference", str(ext_root), False, "PATH NOT FOUND"))

    # Auxiliary source folder inside Post-Disaster-Dataset-main: compare against it,
    # but never include it in train/validate/test metrics or split-independence counts.
    aux = find_child(dataset, ["155real survivor"])
    if aux is not None:
        refs["ref_155real_survivor"] = aux
        checks.append(("155real survivor auxiliary source", str(aux), True, "found; reference only, not an official split"))
    else:
        checks.append(("155real survivor auxiliary source", str(dataset / "155real survivor"), False, "not found"))

    for item in args.source or []:
        if "=" not in item:
            checks.append(("custom --source", item, False, "INVALID; expected NAME=PATH"))
            continue
        n, raw_path = item.split("=", 1)
        path = Path(raw_path).expanduser()
        if path.is_dir():
            refs["ref_" + n] = path
            checks.append((f"custom source {n}", str(path), True, "found"))
        else:
            checks.append((f"custom source {n}", str(path), False, "PATH NOT FOUND"))

    return refs, checks


def find_label(image_path, split_root):
    """Try the usual YOLO layouts. Returns (label_path or None, rule used)."""
    parts = list(image_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if cand.exists():
                return cand, "images->labels"
            break
    cand = image_path.with_suffix(".txt")
    if cand.exists():
        return cand, "same_folder"
    rel = image_path.relative_to(split_root)
    cand = split_root / "labels" / rel.with_suffix(".txt")
    if cand.exists():
        return cand, "split/labels/<rel>"
    cand = split_root / "labels" / (image_path.stem + ".txt")
    if cand.exists():
        return cand, "split/labels/<stem>"
    return None, "missing"


# ======================================================================
# Per-image pass: bytes -> md5, size/format, dHash, colour histogram
# ======================================================================
def decode(path, flags):
    data = np.fromfile(str(path), dtype=np.uint8)  # np.fromfile + imdecode survives non-ASCII Windows paths
    return data, cv2.imdecode(data, flags)


def parse_name(stem):
    m = P_ROBOFLOW.match(stem)
    rf_base = m.group("base") if m else None
    core = rf_base if rf_base else stem
    m = P_SEQ_FRAME.match(core)
    if m:
        return "seq_frame", m.group("seq"), int(m.group("frame")), None, rf_base
    ms = list(DIGITS.finditer(core))
    if ms:
        m = ms[-1]
        tail = core[m.end():].strip("_")
        crop = tail if tail.isdigit() else None
        prefix = core[:m.start()].rstrip("_")
        return "prefix_frame", prefix or "_", int(m.group()), crop, rf_base
    return "unmatched", None, None, None, rf_base


def analyse_image(task):
    set_name, path, root = task
    rec = {"set": set_name, "path": path, "rel": str(path.relative_to(root)), "stem": path.stem,
           "ext": path.suffix.lower(), "error": ""}
    try:
        rec["bytes"] = path.stat().st_size
        with Image.open(path) as im:
            rec["w"], rec["h"] = im.size
            rec["format"], rec["mode"] = im.format, im.mode
        data, img = decode(path, cv2.IMREAD_REDUCED_COLOR_2)
        rec["md5"] = hashlib.md5(data.tobytes()).hexdigest()
        if img is None:
            rec["error"] = "undecodable_image"
            return rec
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
        bits = (g[:, 1:] > g[:, :-1]).flatten()
        v = 0
        for b in bits:
            v = (v << 1) | int(b)
        rec["dhash"] = np.uint64(v)
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256]).flatten().astype(np.float32)
        hist /= max(hist.sum(), 1.0)
        rec["hist"] = np.sqrt(hist)                 # Hellinger: cosine of sqrt-histograms
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    kind, seq, frame, crop, rf = parse_name(rec["stem"])
    rec.update(name_kind=kind, seq=seq, frame=frame, crop=crop, rf_base=rf)
    return rec


def hamming_row(h, arr):
    x = np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8)
    return POPCOUNT[x].sum(axis=1)


# ======================================================================
# Labels
# ======================================================================
def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_labels(rec, split_root):
    """Fills rec['boxes'] (pixel xyxy), rec['label_state'], rec['issues'], rec['classes']."""
    rec["boxes"], rec["issues"], rec["classes"], rec["box_rows"] = [], [], [], []
    lp, rule = find_label(rec["path"], split_root)
    rec["label_rule"] = rule
    if lp is None:
        rec["label_state"] = "missing"
        rec["issues"].append(("missing_label_file", ""))
        return
    rec["label_file"] = str(lp)
    w, h = rec.get("w", 0), rec.get("h", 0)
    raw = lp.read_text(encoding="utf-8", errors="replace").splitlines()
    lines = [(n, l.split()) for n, l in enumerate(raw, 1) if l.strip()]
    if not lines:
        rec["label_state"] = "empty"
        return
    rec["label_state"] = "ok"
    seen = set()
    for n, v in lines:
        if len(v) < 5:
            rec["issues"].append(("too_few_fields", f"line {n}"))
            continue
        try:
            cls = int(float(v[0]))
            xc, yc, bw, bh = map(float, v[1:5])
        except ValueError:
            rec["issues"].append(("non_numeric", f"line {n}"))
            continue
        if len(v) > 5:
            rec["issues"].append(("extra_fields_polygon_or_conf", f"line {n} ({len(v)} fields)"))
        if cls != 0:
            rec["issues"].append(("class_id_not_0", f"line {n}: {cls}"))
        if bw <= 0 or bh <= 0:
            rec["issues"].append(("zero_or_negative_area", f"line {n}"))
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and bw <= 1 and bh <= 1):
            rec["issues"].append(("coordinates_out_of_range", f"line {n}"))
            continue
        if xc - bw / 2 < -1e-3 or yc - bh / 2 < -1e-3 or xc + bw / 2 > 1 + 1e-3 or yc + bh / 2 > 1 + 1e-3:
            rec["issues"].append(("box_leaves_image", f"line {n}"))
        key = (cls,) + tuple(round(x, 5) for x in (xc, yc, bw, bh))
        if key in seen:
            rec["issues"].append(("exact_duplicate_box", f"line {n}"))
            continue
        seen.add(key)
        pw, ph = bw * w, bh * h
        if pw < 1 or ph < 1:
            rec["issues"].append(("sub_pixel_box", f"line {n}: {pw:.2f}x{ph:.2f}px"))
        box = ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)
        rec["boxes"].append(box)
        rec["classes"].append(cls)
        area = pw * ph
        size = "small" if area < SMALL_AREA else ("medium" if area < MEDIUM_AREA else "large")
        rec["box_rows"].append({"split": rec["set"], "file": rec["rel"], "class": cls, "w_px": round(pw, 1), "h_px": round(ph, 1),
                                "area_px2": round(area, 1), "size_class": size, "aspect_h_over_w": round(ph / pw, 2) if pw else "",
                                "rel_area": round(bw * bh, 5), "w_norm": round(bw, 4), "h_norm": round(bh, 4)})
    if len(rec["boxes"]) <= 400:   # near-duplicate boxes (IoU > 0.9) = double annotation of one person
        b = rec["boxes"]
        for i in range(len(b)):
            for j in range(i + 1, len(b)):
                if iou(b[i], b[j]) > 0.9:
                    rec["issues"].append(("near_duplicate_boxes_iou>0.9", f"boxes {i}&{j}"))


def quant(values, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    if not len(values):
        return {}
    a = np.asarray(values, float)
    return {f"p{int(q * 100):02d}": round(float(np.quantile(a, q)), 2) for q in qs}


# ======================================================================
# Geometry: ORB + RANSAC homography, plausibility checks, box projection
# ======================================================================
class Features:
    def __init__(self, work=1024, limit=300):
        self.orb = cv2.ORB_create(nfeatures=2500)
        self.work, self.limit, self.cache, self.order = work, limit, {}, []

    def get(self, rec):
        key = str(rec["path"])
        if key in self.cache:
            return self.cache[key]
        _, gray = decode(rec["path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("unreadable")
        s = min(1.0, self.work / max(gray.shape))
        if s < 1:
            gray = cv2.resize(gray, (int(gray.shape[1] * s), int(gray.shape[0] * s)), interpolation=cv2.INTER_AREA)
        kp, desc = self.orb.detectAndCompute(gray, None)
        pts = np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32)
        item = {"pts": pts, "desc": desc, "gray": gray, "s": s}
        self.cache[key] = item
        self.order.append(key)
        if len(self.order) > self.limit:
            self.cache.pop(self.order.pop(0), None)
        return item


BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def geo_match(rec_a, rec_b, feats):
    """Homography A->B. Returns a dict of evidence (never raises)."""
    out = {"geo_status": "error", "inliers": 0, "inlier_ratio": 0.0, "scale": "", "shift_px": "", "overlap_of_b": "",
           "aligned_mad": "", "relation": "", "a_boxes_in_b": 0, "a_boxes_matching_b": 0}
    try:
        fa, fb = feats.get(rec_a), feats.get(rec_b)
        if fa["desc"] is None or fb["desc"] is None or len(fa["pts"]) < 12 or len(fb["pts"]) < 12:
            out["geo_status"] = "too_few_features"
            return out, None
        good = []
        for pair in BF.knnMatch(fa["desc"], fb["desc"], k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        if len(good) < 12:
            out.update(geo_status="no_geometric_match", inliers=len(good))
            return out, None
        src = np.float32([fa["pts"][m.queryIdx] for m in good])
        dst = np.float32([fb["pts"][m.trainIdx] for m in good])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None or mask is None:
            out["geo_status"] = "no_geometric_match"
            return out, None
        inl = int(mask.sum())
        out["inliers"], out["inlier_ratio"] = inl, round(inl / len(good), 3)
        wa, ha, wb, hb = rec_a["w"], rec_a["h"], rec_b["w"], rec_b["h"]
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        scale = float(np.sqrt(abs(det)) / max(abs(H[2, 2]), 1e-9))
        corners = np.float32([[[0, 0]], [[wa, 0]], [[wa, ha]], [[0, ha]]])
        quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        plausible = det > 0 and 0.25 <= scale <= 4.0 and cv2.isContourConvex(np.int32(quad))
        # overlap: fraction of B's area covered by A's projected outline (drawn on a quarter-size canvas)
        canvas = np.zeros((max(1, hb // 4), max(1, wb // 4)), np.uint8)
        cv2.fillConvexPoly(canvas, np.int32(quad / 4), 1)
        overlap = float(canvas.mean())
        c = H @ np.array([wa / 2, ha / 2, 1.0])
        c = c[:2] / c[2]
        shift = float(np.hypot(c[0] - wb / 2, c[1] - hb / 2))
        mad = ""
        if plausible:
            sa, sb = fa["s"], fb["s"]
            M = np.diag([sb, sb, 1.0]) @ H @ np.linalg.inv(np.diag([sa, sa, 1.0]))
            gb = fb["gray"]
            warped = cv2.warpPerspective(fa["gray"], M, (gb.shape[1], gb.shape[0]))
            valid = cv2.warpPerspective(np.ones_like(fa["gray"]), M, (gb.shape[1], gb.shape[0])) > 0
            if valid.any():
                mad = round(float(np.abs(warped.astype(np.float32) - gb.astype(np.float32))[valid].mean()), 2)
        out.update(scale=round(scale, 3), shift_px=round(shift, 1), overlap_of_b=round(overlap, 3), aligned_mad=mad)
        strong = plausible and inl >= 30 and out["inlier_ratio"] >= 0.25 and overlap >= 0.10
        if strong:
            out["geo_status"] = "verified_same_scene"
            if shift < 3 and abs(scale - 1) < 0.01 and mad != "" and mad < 4:
                out["relation"] = "near_identical_same_view"
            elif abs(scale - 1) <= 0.12:
                out["relation"] = "same_scene_shifted_view"
            else:
                out["relation"] = "same_scene_different_scale_or_crop"
            # project A's annotated people onto B: how many land on B's annotated people?
            for (x1, y1, x2, y2) in rec_a.get("boxes", []):
                pts = cv2.perspectiveTransform(np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]]), H).reshape(-1, 2)
                pb = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
                if 0 <= (pb[0] + pb[2]) / 2 < wb and 0 <= (pb[1] + pb[3]) / 2 < hb:
                    out["a_boxes_in_b"] += 1
                    if rec_b.get("boxes") and max(iou(pb, bb) for bb in rec_b["boxes"]) >= 0.5:
                        out["a_boxes_matching_b"] += 1
        elif inl >= 12:
            out["geo_status"] = "weak_geometric_match"
        else:
            out["geo_status"] = "no_geometric_match"
        return out, H
    except Exception as exc:
        out["geo_status"] = f"error:{type(exc).__name__}"
        return out, None


def montage(out, name, rec_a, rec_b, H, title):
    def load(rec):
        _, img = decode(rec["path"], cv2.IMREAD_COLOR)
        return img
    a, b = load(rec_a), load(rec_b)
    if a is None or b is None:
        return None

    def fit(img, w=900):
        s = w / img.shape[1]
        return cv2.resize(img, (w, max(1, int(img.shape[0] * s)))), s
    pa, sa = fit(a)
    pb, sb = fit(b)
    for (x1, y1, x2, y2) in rec_a.get("boxes", []):
        cv2.rectangle(pa, (int(x1 * sa), int(y1 * sa)), (int(x2 * sa), int(y2 * sa)), (0, 255, 0), 1)
    for (x1, y1, x2, y2) in rec_b.get("boxes", []):
        cv2.rectangle(pb, (int(x1 * sb), int(y1 * sb)), (int(x2 * sb), int(y2 * sb)), (0, 255, 0), 1)
    if H is not None:
        for (x1, y1, x2, y2) in rec_a.get("boxes", []):
            p = cv2.perspectiveTransform(np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]]), H).reshape(-1, 2)
            cv2.rectangle(pb, (int(p[:, 0].min() * sb), int(p[:, 1].min() * sb)), (int(p[:, 0].max() * sb), int(p[:, 1].max() * sb)), (0, 215, 255), 1)
    h = max(pa.shape[0], pb.shape[0])
    canvas = np.full((h + 66, pa.shape[1] + pb.shape[1], 3), 30, np.uint8)
    canvas[66:66 + pa.shape[0], :pa.shape[1]] = pa
    canvas[66:66 + pb.shape[0], pa.shape[1]:] = pb
    for i, line in enumerate(title[:3]):
        cv2.putText(canvas, line[:170], (6, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    out.image(name, canvas)
    return name


# ======================================================================
# Main
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(PROJECT / "Post-Disaster-Dataset-main"))
    ap.add_argument("--source", action="append", help="NAME=PATH extra reference image source")
    ap.add_argument("--p70-root", default=None, help="Override 70_percent reference root; default: PROJECT/dataset/70_percent")
    ap.add_argument("--pdd-reference-root", default=None, help="Override prior pdd_yolo reference root; default: PROJECT/pdd_yolo")
    ap.add_argument("--external-reference-root", default=None, help="Override external_eval images folder; default: PROJECT/external_eval/images")
    ap.add_argument("--max-geo-pairs", type=int, default=4000)
    ap.add_argument("--ref-geo-pairs", type=int, default=1500)
    ap.add_argument("--frame-window", type=int, default=10)
    ap.add_argument("--dhash-candidate", type=int, default=12)
    ap.add_argument("--color-sim", type=float, default=0.93)
    ap.add_argument("--montages-per-group", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    dataset = Path(args.dataset)
    if not dataset.is_dir():
        print(f"ERROR: dataset folder not found: {dataset}")
        sys.exit(1)
    dataset = dataset.resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    audit_root = (PROJECT / "audit_outputs" / f"post_disaster_audit_{stamp}")
    if audit_root.resolve().is_relative_to(dataset):
        print("ERROR: output folder would be inside the dataset. Aborting.")
        sys.exit(1)
    audit_root.mkdir(parents=True, exist_ok=False)
    out = Out(audit_root)
    P = out.P
    snap_before = snapshot(dataset)

    main_sets = discover_main_sets(dataset)
    refs, reference_checks = discover_references(args, dataset)
    if not any(k in main_sets for k in ("train", "validate", "test")):
        print("ERROR: no train/validate/test folders found directly inside", dataset)
        sys.exit(1)
    set_order = [s for s in ("train", "validate", "test") if s in main_sets] + [s for s in main_sets if s not in ("train", "validate", "test")]

    P("=" * 76)
    P("POST-DISASTER-DATASET-MAIN : READ-ONLY AUDIT")
    P("=" * 76)
    P(f"Dataset : {dataset}")
    P(f"Output  : {audit_root}")
    P(f"Sets audited      : {', '.join(f'{k}={v.name}' for k, v in main_sets.items())}")
    P(f"Reference sources : {', '.join(f'{k}={v}' for k, v in refs.items()) or 'none found'}")
    P("\nReference path discovery (missing paths are reported; attribution is incomplete when a source is absent):")
    for label, path_text, found, detail in reference_checks:
        P(f"  [{'FOUND' if found else 'MISSING'}] {label}: {path_text} ({detail})")
    out.json("config.json", {"dataset": str(dataset), "args": vars(args), "main_sets": {k: str(v) for k, v in main_sets.items()},
                             "reference_sources": {k: str(v) for k, v in refs.items()},
                             "reference_path_checks": reference_checks, "snapshot_before": snap_before})

    # ------------------------------------------------------------------
    # A. Structure, README, model folder
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nA. DATASET STRUCTURE\n" + "=" * 76)
    for child in sorted(dataset.iterdir()):
        if child.is_dir():
            n_img = sum(1 for p in child.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
            n_txt = sum(1 for p in child.rglob("*.txt"))
            subs = sorted(c.name for c in child.iterdir() if c.is_dir())[:8]
            P(f"  [dir ] {child.name:<28} images={n_img:<6} .txt={n_txt:<6} subfolders={subs}")
        else:
            P(f"  [file] {child.name:<28} {child.stat().st_size} bytes")
    readme = next((p for p in dataset.iterdir() if p.name.lower().startswith("readme")), None)
    if readme:
        P(f"\n  README ({readme.name}) first 60 lines:")
        for line in readme.read_text(encoding="utf-8", errors="replace").splitlines()[:60]:
            P("    | " + line[:150])
    else:
        P("\n  No README found.")
    model_dir = find_child(dataset, ["model", "models"])
    if model_dir:
        P(f"\n  model/ folder contents (listed only, never loaded): "
          f"{[(p.name, p.stat().st_size) for p in sorted(model_dir.rglob('*')) if p.is_file()][:15]}")
    for extra in dataset.rglob("*"):
        if extra.is_file() and extra.suffix.lower() in {".yaml", ".yml", ".json", ".md", ".csv"} and extra != readme:
            P(f"  documentation-like file: {extra.relative_to(dataset)}")

    # ------------------------------------------------------------------
    # Per-image pass over main sets and reference sources
    # ------------------------------------------------------------------
    tasks = []
    for s in set_order:
        tasks += [(s, p, main_sets[s]) for p in list_images(main_sets[s])]
    n_main = len(tasks)
    for s, root in refs.items():
        tasks += [(s, p, root) for p in list_images(root)]
    P(f"\nHashing and reading {n_main} dataset images + {len(tasks) - n_main} reference images ...")
    recs = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, r in enumerate(pool.map(analyse_image, tasks), 1):
            recs.append(r)
            progress("images", i, len(tasks))
    for i, r in enumerate(recs):
        r["id"] = i
    bad = [r for r in recs if r["error"]]
    for r in bad:
        P(f"  [warn] {r['set']}/{r['rel']}: {r['error']}")
    main_recs = [r for r in recs[:n_main] if not r["error"] or "dhash" in r]
    ref_recs = [r for r in recs[n_main:] if "dhash" in r]
    main_recs = [r for r in main_recs if "dhash" in r]
    by_set = {s: [r for r in main_recs if r["set"] == s] for s in set_order}

    for s in set_order:
        for r in by_set[s]:
            read_labels(r, main_sets[s])

    # ------------------------------------------------------------------
    # A/B. Counts and quality
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nA/B. PER-SPLIT COUNTS AND ANNOTATION QUALITY\n" + "=" * 76)
    split_stats = {}
    issue_rows, box_rows = [], []
    for s in set_order:
        rs = by_set[s]
        boxes = [b for r in rs for b in r["box_rows"]]
        box_rows += boxes
        for r in rs:
            for code, detail in r["issues"]:
                issue_rows.append({"split": s, "file": r["rel"], "issue": code, "detail": detail})
        areas = [b["area_px2"] for b in boxes]
        sides = [float(np.sqrt(a)) for a in areas]
        sizes = Counter(b["size_class"] for b in boxes)
        nbox = len(boxes)
        counts = [len(r["boxes"]) for r in rs]
        issue_counter = Counter(code for r in rs for code, _ in r["issues"])
        fmt = Counter(f"{r['format']}/{r['ext']}" for r in rs)
        dims = Counter(f"{r['w']}x{r['h']}" for r in rs)
        wh_pairs = Counter((b["w_norm"], b["h_norm"]) for b in boxes)
        split_stats[s] = {
            "images": len(rs), "label_files_found": sum(r["label_state"] != "missing" for r in rs),
            "missing_labels": sum(r["label_state"] == "missing" for r in rs),
            "empty_labels(background)": sum(r["label_state"] == "empty" for r in rs),
            "persons(valid boxes)": nbox,
            "boxes_per_image": {"mean": round(nbox / len(rs), 2) if rs else 0, "median": statistics.median(counts) if counts else 0, "max": max(counts) if counts else 0},
            "label_layout_rules": dict(Counter(r["label_rule"] for r in rs)),
            "formats": dict(fmt), "top_dimensions": dict(dims.most_common(6)),
            "class_ids": dict(Counter(c for r in rs for c in r["classes"])),
            "box_sqrt_area_px": quant(sides),
            "size_classes": {k: sizes.get(k, 0) for k in ("small", "medium", "large")},
            "size_class_pct": {k: round(100 * sizes.get(k, 0) / nbox, 1) if nbox else 0 for k in ("small", "medium", "large")},
            "tiny_lt_16px_pct": round(100 * sum(x < 16 for x in sides) / nbox, 1) if nbox else 0,
            "issues": dict(issue_counter),
            "unusual": {
                "images_with_>100_boxes": sum(c > 100 for c in counts),
                "boxes_covering_>25pct_of_image": sum(b["rel_area"] > 0.25 for b in boxes),
                "boxes_extreme_aspect(h/w>8 or <0.125)": sum(1 for b in boxes if b["aspect_h_over_w"] != "" and (b["aspect_h_over_w"] > 8 or b["aspect_h_over_w"] < 0.125)),
                "most_common_box_size_share_pct": round(100 * wh_pairs.most_common(1)[0][1] / nbox, 1) if nbox else 0,
            },
            "extension_format_mismatch": sum(1 for r in rs if (r["ext"] in (".jpg", ".jpeg") and r["format"] != "JPEG") or (r["ext"] == ".png" and r["format"] != "PNG")),
        }
        st = split_stats[s]
        P(f"\n[{s}] ({main_sets[s].name})")
        P(f"  images {st['images']} | labels found {st['label_files_found']} | missing {st['missing_labels']} | empty {st['empty_labels(background)']}")
        P(f"  persons {nbox} | per image mean {st['boxes_per_image']['mean']}, median {st['boxes_per_image']['median']}, max {st['boxes_per_image']['max']}")
        P(f"  dimensions {st['top_dimensions']} | formats {st['formats']}")
        P(f"  box size (sqrt area px) {st['box_sqrt_area_px']}")
        P(f"  size classes small/medium/large: {st['size_classes']}  ({st['size_class_pct']} %)  tiny<16px: {st['tiny_lt_16px_pct']} %")
        P(f"  label issues: {st['issues'] or 'none'}")
        P(f"  unusual patterns: {st['unusual']}")
    out.csv("split_statistics.csv", [{"split": s, **{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in st.items()}} for s, st in split_stats.items()])
    out.csv("label_issues.csv", issue_rows)
    out.csv("boxes.csv", box_rows)

    # ------------------------------------------------------------------
    # C. Cross-split candidate generation
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nC. CROSS-SPLIT LEAKAGE INVESTIGATION\n" + "=" * 76)
    rank = {s: i for i, s in enumerate(set_order)}
    pairs = {}

    def add(i, j, **kw):
        a, b = (i, j) if rank[recs[i]["set"]] <= rank[recs[j]["set"]] else (j, i)
        p = pairs.setdefault((a, b), {"md5": False, "dhash": None, "color": None, "names": [], "gap": None})
        if kw.get("md5"):
            p["md5"] = True
        if kw.get("dhash") is not None:
            p["dhash"] = kw["dhash"] if p["dhash"] is None else min(p["dhash"], kw["dhash"])
        if kw.get("color") is not None:
            p["color"] = kw["color"] if p["color"] is None else max(p["color"], kw["color"])
        if kw.get("name"):
            p["names"].append(kw["name"])
        if kw.get("gap") is not None:
            p["gap"] = kw["gap"] if p["gap"] is None else min(p["gap"], kw["gap"])

    ids = np.array([r["id"] for r in main_recs])
    sets_arr = np.array([r["set"] for r in main_recs])
    hashes = np.array([r["dhash"] for r in main_recs], dtype=np.uint64)
    hist = np.stack([r["hist"] for r in main_recs]) if main_recs else np.zeros((0, 512), np.float32)

    # exact duplicates (MD5) - within and across splits
    by_md5 = defaultdict(list)
    for r in main_recs:
        by_md5[r["md5"]].append(r)
    within_exact = 0
    for grp in by_md5.values():
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                if grp[a]["set"] != grp[b]["set"]:
                    add(grp[a]["id"], grp[b]["id"], md5=True, dhash=0)
                else:
                    within_exact += 1
    P(f"  exact-duplicate file pairs inside the same split (redundancy, not leakage): {within_exact}")

    # perceptual-hash candidates + colour-histogram nearest neighbours
    within_near = Counter()
    sim = hist @ hist.T if len(hist) else None
    for k, r in enumerate(main_recs):
        d = hamming_row(hashes[k], hashes)
        for m in np.nonzero(d <= args.dhash_candidate)[0]:
            if m == k:
                continue
            if sets_arr[m] != r["set"]:
                add(r["id"], main_recs[m]["id"], dhash=int(d[m]))
            elif d[m] <= 3 and m > k:
                within_near[r["set"]] += 1
        # top-3 most colour-similar images in OTHER splits (catches shifted views that break dHash)
        other = np.nonzero(sets_arr != r["set"])[0]
        if len(other):
            s_other = sim[k, other]
            for t in np.argsort(-s_other)[:3]:
                if s_other[t] >= args.color_sim:
                    add(r["id"], main_recs[other[t]]["id"], color=float(s_other[t]))
        progress("hash/colour candidates", k + 1, len(main_recs))
    P(f"  near-duplicate (dHash<=3) pairs inside the same split: {dict(within_near)}")

    # filename / sequence relations (tier 4 unless verified)
    seq_groups = defaultdict(list)
    parent_groups = defaultdict(list)
    rf_groups = defaultdict(list)
    for r in main_recs:
        if r["seq"] is not None:
            seq_groups[(r["name_kind"], r["seq"])].append(r)
            parent_groups[(r["name_kind"], r["seq"], r["frame"])].append(r)
        if r["rf_base"]:
            rf_groups[r["rf_base"]].append(r)
    for grp in parent_groups.values():
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                if grp[a]["set"] != grp[b]["set"]:
                    add(grp[a]["id"], grp[b]["id"], name="same_parent_frame_or_crop", gap=0)
    for grp in rf_groups.values():
        for a in range(len(grp)):
            for b in range(a + 1, len(grp)):
                if grp[a]["set"] != grp[b]["set"]:
                    add(grp[a]["id"], grp[b]["id"], name="same_roboflow_source_image", gap=0)
    for grp in seq_groups.values():
        grp = sorted(grp, key=lambda r: r["frame"])
        frames = [r["frame"] for r in grp]
        for a, r in enumerate(grp):
            lo = bisect.bisect_left(frames, r["frame"] - args.frame_window)
            hi = bisect.bisect_right(frames, r["frame"] + args.frame_window)
            for b in range(lo, hi):
                o = grp[b]
                if o["id"] > r["id"] and o["set"] != r["set"]:
                    gap = abs(o["frame"] - r["frame"])
                    add(r["id"], o["id"], name=f"neighbouring_frame<={args.frame_window}", gap=gap)
    P(f"  candidate cross-split pairs collected: {len(pairs)}")

    # priority queue for geometric verification
    def priority(key):
        p = pairs[key]
        if p["md5"]:
            return (-1, 0)
        if any(n.startswith("same_") for n in p["names"]):
            return (0, p["dhash"] if p["dhash"] is not None else 99)
        if p["dhash"] is not None and p["dhash"] <= 6:
            return (1, p["dhash"])
        if p["gap"] is not None:
            return (2, p["gap"])
        if p["dhash"] is not None:
            return (3, p["dhash"])
        return (4, -(p["color"] or 0))
    order = sorted(pairs, key=priority)
    # frame-neighbour pairs: only the 2 nearest per (image, other split) are verified; the rest stay tier 4
    per_img_budget = Counter()
    to_verify = []
    for key in order:
        p = pairs[key]
        if p["md5"]:
            continue
        pri = priority(key)[0]
        if pri == 2:
            tag = (key[0], recs[key[1]]["set"])
            if per_img_budget[tag] >= 2:
                continue
            per_img_budget[tag] += 1
        to_verify.append(key)
    skipped_for_budget = max(0, len(to_verify) - args.max_geo_pairs)
    to_verify = to_verify[: args.max_geo_pairs]
    P(f"  geometric verification: {len(to_verify)} pairs queued (budget {args.max_geo_pairs}); "
      f"{skipped_for_budget} candidate pairs will remain UNVERIFIED because of the budget")

    feats = Features()
    geo_errors = []
    for n, key in enumerate(to_verify, 1):
        res, H = geo_match(recs[key[0]], recs[key[1]], feats)
        pairs[key]["geo"], pairs[key]["H"] = res, H
        if res["geo_status"].startswith("error"):
            geo_errors.append({"a": recs[key[0]]["rel"], "b": recs[key[1]]["rel"], "status": res["geo_status"]})
        progress("geometric verification", n, len(to_verify), step=max(1, len(to_verify) // 20))
    if geo_errors:
        P(f"  [warn] {len(geo_errors)} geometric verifications raised errors (see geometry_errors.csv); they are NOT counted as matches")
        out.csv("geometry_errors.csv", geo_errors)

    # tier assignment
    def tier_of(p):
        if p["md5"]:
            return 1
        g = p.get("geo")
        if g and g["geo_status"] == "verified_same_scene":
            return 2
        if (p["dhash"] is not None and p["dhash"] <= args.dhash_candidate) or p["color"] is not None or (g and g["geo_status"] == "weak_geometric_match"):
            return 3
        return 4

    pair_rows = []
    for key, p in pairs.items():
        a, b = recs[key[0]], recs[key[1]]
        g = p.get("geo") or {}
        t = tier_of(p)
        pair_rows.append({
            "tier": t, "tier_name": TIER_NAMES[t], "split_a": a["set"], "file_a": a["rel"], "split_b": b["set"], "file_b": b["rel"],
            "md5_identical": p["md5"], "dhash_distance": p["dhash"] if p["dhash"] is not None else "",
            "colour_similarity": round(p["color"], 3) if p["color"] is not None else "", "filename_relations": ";".join(sorted(set(p["names"]))),
            "frame_gap": p["gap"] if p["gap"] is not None else "",
            "geometry": g.get("geo_status", "not_verified"), "relation": g.get("relation", ""), "inliers": g.get("inliers", ""),
            "inlier_ratio": g.get("inlier_ratio", ""), "scale": g.get("scale", ""), "shift_px": g.get("shift_px", ""),
            "overlap_of_b": g.get("overlap_of_b", ""), "aligned_mad": g.get("aligned_mad", ""),
            "a_people_landing_in_b": g.get("a_boxes_in_b", ""), "a_people_matching_b_people_iou50": g.get("a_boxes_matching_b", ""),
            "a_id": key[0], "b_id": key[1],
        })
    pair_rows.sort(key=lambda r: (r["tier"], r["split_a"], r["split_b"]))
    out.csv("cross_split_pairs.csv", pair_rows)

    # pair counts and UNIQUE image counts
    P("\n  Pair counts by tier and split pair  (pairs / unique images in A / unique images in B)")
    split_pairs = sorted({(r["split_a"], r["split_b"]) for r in pair_rows}, key=lambda x: (rank[x[0]], rank[x[1]]))
    exposure_summary = {}
    for sa, sb in split_pairs:
        P(f"   {sa} <-> {sb}")
        exposure_summary[f"{sa}<->{sb}"] = {}
        for t in (1, 2, 3, 4):
            rows = [r for r in pair_rows if r["split_a"] == sa and r["split_b"] == sb and r["tier"] == t]
            ua, ub = {r["file_a"] for r in rows}, {r["file_b"] for r in rows}
            exposure_summary[f"{sa}<->{sb}"][TIER_NAMES[t]] = {"pairs": len(rows), "unique_a": len(ua), "unique_b": len(ub)}
            P(f"      tier {t} {TIER_NAMES[t]:<28}{len(rows):>7} pairs  {len(ua):>6} / {len(ub):<6}")

    # relation breakdown of verified pairs
    rel_counts = Counter((r["split_a"] + "<->" + r["split_b"], r["relation"]) for r in pair_rows if r["tier"] == 2)
    if rel_counts:
        P("\n  Verified overlap types (tier 2):")
        for (sp, rel), c in sorted(rel_counts.items()):
            P(f"      {sp:<28}{rel:<40}{c}")
    ppl = [(r["a_people_landing_in_b"], r["a_people_matching_b_people_iou50"]) for r in pair_rows if r["tier"] == 2 and r["a_people_landing_in_b"] not in ("", 0)]
    if ppl:
        P(f"  In verified pairs, {sum(m for _, m in ppl)} of {sum(l for l, _ in ppl)} projected annotated people from the first image land on an annotated person in the second (IoU>=0.5).")

    # ------------------------------------------------------------------
    # E. Sequence structure and exposure per image
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nE. SEQUENCES, SPLIT INDEPENDENCE, GROUPS\n" + "=" * 76)
    seq_rows = []
    for (kind, seq), grp in sorted(seq_groups.items(), key=lambda x: str(x[0])):
        per = defaultdict(list)
        for r in grp:
            per[r["set"]].append(r["frame"])
        row = {"name_kind": kind, "sequence": seq, "n_splits": len(per), "images": len(grp)}
        for s in set_order:
            row[s] = len(per.get(s, []))
        gaps = [min(abs(x - y) for x in per[sa] for y in per[sb]) for i, sa in enumerate(sorted(per)) for sb in sorted(per)[i + 1:]]
        row["min_cross_split_frame_gap"] = min(gaps) if gaps else ""
        seq_rows.append(row)
    out.csv("sequence_split_matrix.csv", seq_rows)
    spanning = [r for r in seq_rows if r["n_splits"] > 1]
    P(f"  filename-derived sequences: {len(seq_rows)}; present in >=2 sets: {len(spanning)}  (filename evidence only)")
    for s in set_order:
        tot = sum(1 for r in by_set[s] if r["seq"] is not None)
        shared = sum(1 for r in by_set[s] if r["seq"] is not None and len({x["set"] for x in seq_groups[(r["name_kind"], r["seq"])]}) > 1)
        if tot:
            P(f"   {s}: {shared}/{tot} images belong to a filename-sequence that also appears in another set")
    P("  Filename patterns per set: " + "; ".join(f"{s}: {dict(Counter(r['name_kind'] for r in by_set[s]))}" for s in set_order))
    P("  Example stems: " + "; ".join(f"{s}: {[r['stem'] for r in by_set[s][:3]]}" for s in set_order))

    # per-image exposure
    exposure_rows = []
    best = defaultdict(lambda: defaultdict(lambda: [9, 0]))   # id -> other split -> [best tier, partners]
    for r in pair_rows:
        for me, other, osplit in ((r["a_id"], r["b_id"], r["split_b"]), (r["b_id"], r["a_id"], r["split_a"])):
            cur = best[me][osplit]
            cur[0] = min(cur[0], r["tier"])
            cur[1] += 1 if r["tier"] <= 3 else 0
    for r in main_recs:
        row = {"split": r["set"], "file": r["rel"]}
        worst = 9
        for o in set_order:
            if o == r["set"]:
                continue
            t, n = best[r["id"]][o] if o in best[r["id"]] else [9, 0]
            row[f"best_tier_vs_{o}"] = t if t < 9 else ""
            worst = min(worst, t)
        row["overall_best_tier"] = worst if worst < 9 else ""
        exposure_rows.append(row)
    out.csv("image_exposure.csv", exposure_rows)

    # per-split verdict numbers
    verdicts = {}
    for s in set_order:
        n = len(by_set[s])
        def exposed(max_tier):
            return sum(1 for r in exposure_rows if r["split"] == s and r["overall_best_tier"] != "" and r["overall_best_tier"] <= max_tier)
        e12, e3, e4 = exposed(2), exposed(3), exposed(4)
        def vs_split(o, max_tier):
            return sum(1 for r in exposure_rows if r["split"] == s and r.get(f"best_tier_vs_{o}", "") != "" and r[f"best_tier_vs_{o}"] <= max_tier)
        if e12:
            status = "CONFIRMED OVERLAP (tier 1-2 evidence)"
        elif e3 or e4:
            status = "SUSPICIOUS (unverified tier 3-4 candidates only)"
        else:
            status = "NO EVIDENCE OF OVERLAP FOUND by these checks"
        verdicts[s] = {"images": n, "verified_overlap_images(tier<=2)": e12, "verified_pct": round(100 * e12 / n, 1) if n else 0,
                       "candidate_images(tier<=3)": e3, "any_flag_images(tier<=4)": e4, "status": status,
                       "verified_by_other_split": {o: vs_split(o, 2) for o in set_order if o != s}}
    P("\n  Per-split independence (unique images with a partner in ANOTHER set):")
    for s, v in verdicts.items():
        P(f"   {s:<24}{v['status']}")
        P(f"      verified (tier<=2): {v['verified_overlap_images(tier<=2)']}/{v['images']} ({v['verified_pct']}%) by set {v['verified_by_other_split']};  "
          f"candidates (tier<=3): {v['candidate_images(tier<=3)']};  any flag (tier<=4): {v['any_flag_images(tier<=4)']}")
    P(f"  NOTE: {skipped_for_budget} candidate pairs were not geometrically verified (budget); verified counts are therefore LOWER BOUNDS.")
    P("  NOTE: scene overlap with tiny/low-texture images or very different viewpoints can evade ORB matching; absence of evidence is not proof of independence.")

    # group file for a future group-wise split (nothing is moved)
    dsu = {}

    def find(x):
        dsu.setdefault(x, x)
        while dsu[x] != x:
            dsu[x] = dsu[dsu[x]]
            x = dsu[x]
        return x
    for r in pair_rows:
        if r["tier"] <= 2:
            dsu[find(r["a_id"])] = find(r["b_id"])
    for grp in list(seq_groups.values()) + list(rf_groups.values()):
        for r in grp[1:]:
            dsu[find(r["id"])] = find(grp[0]["id"])
    comp = defaultdict(list)
    for r in main_recs:
        comp[find(r["id"])].append(r)
    group_rows = []
    for gi, (_, members) in enumerate(sorted(comp.items(), key=lambda kv: -len(kv[1]))):
        for r in members:
            group_rows.append({"group_id": f"G{gi:05d}", "group_size": len(members), "splits_in_group": ";".join(sorted({m["set"] for m in members})), "split": r["set"], "file": r["rel"]})
    out.csv("groups_for_group_wise_split.csv", group_rows)
    multi = [m for m in comp.values() if len({x["set"] for x in m}) > 1]
    P(f"  groups (verified overlap + same filename sequence/parent): {len(comp)}; spanning >=2 splits: {len(multi)} "
      f"containing {sum(len(m) for m in multi)} images (written to groups_for_group_wise_split.csv; no data was moved)")

    # ------------------------------------------------------------------
    # D. Source attribution
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nD. SOURCE IDENTIFICATION\n" + "=" * 76)
    ref_md5 = defaultdict(list)
    for r in ref_recs:
        ref_md5[r["md5"]].append(r)
    ref_hashes = np.array([r["dhash"] for r in ref_recs], dtype=np.uint64) if ref_recs else None
    attribution = {}
    ref_queue = []
    for r in main_recs:
        if r["md5"] in ref_md5:
            m = ref_md5[r["md5"]][0]
            attribution[r["id"]] = {"source": m["set"], "confidence": "HIGH", "evidence": f"byte-identical file to {m['rel']}", "matched": m["rel"]}
            continue
        if ref_hashes is not None and len(ref_hashes):
            d = hamming_row(r["dhash"], ref_hashes)
            for m in np.argsort(d)[:2]:
                if d[m] <= 8:
                    ref_queue.append((int(d[m]), r["id"], ref_recs[m]["id"]))
    ref_queue.sort()
    ref_queue = ref_queue[: args.ref_geo_pairs]
    P(f"  main images with byte-identical match in a reference source: {len(attribution)}")
    P(f"  geometric verification against reference sources: {len(ref_queue)} candidate pairs (budget {args.ref_geo_pairs})")
    for n, (d, i, j) in enumerate(ref_queue, 1):
        if i in attribution and attribution[i]["confidence"] == "HIGH":
            continue
        res, _ = geo_match(recs[i], recs[j], feats)
        if res["geo_status"] == "verified_same_scene":
            conf = "HIGH" if res["relation"] == "near_identical_same_view" else "MEDIUM"
            ev = f"{res['relation']} with {recs[j]['rel']} (inliers {res['inliers']}, dHash {d})"
            if i not in attribution or (conf == "HIGH" and attribution[i]["confidence"] != "HIGH"):
                attribution[i] = {"source": recs[j]["set"], "confidence": conf,
                                  "evidence": ev + ("" if conf == "HIGH" else " - SAME FOOTAGE, not the same file"), "matched": recs[j]["rel"]}
        progress("reference verification", n, len(ref_queue), step=max(1, len(ref_queue) // 10))

    attr_rows = []
    groups_sig = defaultdict(Counter)
    for r in main_recs:
        sig = f"{r['name_kind']} | {r['w']}x{r['h']} | {r['ext']}"
        groups_sig[sig][r["set"]] += 1
        a = attribution.get(r["id"])
        if a is None:
            a = {"source": "UNATTRIBUTED", "confidence": "NONE", "evidence": "no byte-identical or geometrically verified match in any reference source", "matched": ""}
        attr_rows.append({"split": r["set"], "file": r["rel"], "source_group": a["source"], "confidence": a["confidence"], "evidence": a["evidence"],
                          "matched_reference_file": a["matched"], "signature(name_kind|size|ext)": sig})
    out.csv("source_attribution.csv", attr_rows)
    P("\n  Source attribution (content/hash evidence only; folder names are NOT used as evidence):")
    for s in set_order:
        c = Counter((r["source_group"], r["confidence"]) for r in attr_rows if r["split"] == s)
        P(f"   {s}: " + (", ".join(f"{k[0]}[{k[1]}]={v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1])) or "no images"))
    P("\n  Likely source GROUPS by shared signature (filename pattern | resolution | extension) - a weak hint only:")
    for sig, c in sorted(groups_sig.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
        P(f"   {sig:<50}" + "  ".join(f"{s}={c.get(s, 0)}" for s in set_order))
    if not refs:
        P("  NO reference sources were found locally (dataset/70_percent, pdd_yolo, external_eval), so no attribution was possible.")
    out.json("source_signature_groups.json", {k: dict(v) for k, v in groups_sig.items()})

    # ------------------------------------------------------------------
    # Montages of representative pairs + random controls
    # ------------------------------------------------------------------
    P("\n  Writing montage images of representative pairs ...")
    montage_rows = []
    flagged = {(r["a_id"], r["b_id"]) for r in pair_rows}
    for sa, sb in split_pairs or []:
        for t in (1, 2, 3, 4):
            cand = [r for r in pair_rows if r["split_a"] == sa and r["split_b"] == sb and r["tier"] == t]
            for r in rng.sample(cand, min(args.montages_per_group, len(cand))):
                key = (r["a_id"], r["b_id"])
                H = pairs[key].get("H")
                if "geo" not in pairs[key] and t in (1, 4):
                    res, H = geo_match(recs[key[0]], recs[key[1]], feats)
                    pairs[key]["geo"] = res
                    r.update(geometry=res["geo_status"], inliers=res["inliers"], relation=res["relation"])
                name = f"montages/{sa}_vs_{sb}/tier{t}_{recs[key[0]]['stem']}__{recs[key[1]]['stem']}.jpg"
                montage(out, name, recs[key[0]], recs[key[1]], H, [f"tier {t} {TIER_NAMES[t]} | {sa} (left) vs {sb} (right)",
                        f"{r['file_a']}  |  {r['file_b']}", f"geometry={r['geometry']} relation={r['relation']} inliers={r['inliers']} dHash={r['dhash_distance']} names={r['filename_relations']}"])
                montage_rows.append({"split_pair": f"{sa} vs {sb}", "tier": t, "file_a": r["file_a"], "file_b": r["file_b"], "geometry": r["geometry"],
                                     "relation": r["relation"], "montage": name})
        # controls: random pairs that were not flagged at all
        for _ in range(3):
            for _try in range(50):
                ra, rb = rng.choice(by_set[sa]), rng.choice(by_set[sb])
                key = (ra["id"], rb["id"])
                if key in flagged:
                    continue
                res, H = geo_match(ra, rb, feats)
                name = f"montages/{sa}_vs_{sb}/control_{ra['stem']}__{rb['stem']}.jpg"
                montage(out, name, ra, rb, H, [f"RANDOM CONTROL (unflagged) | {sa} vs {sb}", f"{ra['rel']} | {rb['rel']}", f"geometry={res['geo_status']} inliers={res['inliers']}"])
                montage_rows.append({"split_pair": f"{sa} vs {sb}", "tier": "control", "file_a": ra["rel"], "file_b": rb["rel"], "geometry": res["geo_status"],
                                     "relation": res["relation"], "montage": name})
                break
    out.csv("montage_index.csv", montage_rows)
    out.csv("cross_split_pairs.csv", pair_rows)   # rewritten so late geometry checks of sampled pairs are included
    ctrl = [m for m in montage_rows if m["tier"] == "control"]
    ctrl_hit = sum(1 for m in ctrl if m["geometry"] == "verified_same_scene")
    P(f"  random unflagged control pairs that nevertheless verified as same-scene: {ctrl_hit}/{len(ctrl)} "
      f"(false-positive check; should be 0, or the verifier is too permissive)")

    # ------------------------------------------------------------------
    # Final assessment (rule-based; thresholds shown)
    # ------------------------------------------------------------------
    P("\n" + "=" * 76 + "\nFINAL EVIDENCE-BASED ASSESSMENT\n" + "=" * 76)
    P("  Rules: CONFIRMED = at least one tier 1-2 pair; SUSPICIOUS = only tier 3-4; otherwise no evidence found (not proof of independence).")
    for s, v in verdicts.items():
        P(f"  {s:<24}{v['status']}  | verified {v['verified_overlap_images(tier<=2)']}/{v['images']} images ({v['verified_pct']}%)")
    if "test" in verdicts and "train" in verdicts:
        v = verdicts["test"]
        clean = v["images"] - v["verified_overlap_images(tier<=2)"]
        P(f"\n  Test set: {v['verified_overlap_images(tier<=2)']} of {v['images']} images have verified overlap with another set; "
          f"{clean} test images show no verified overlap and can be used as a cautious 'clean subset' (see image_exposure.csv).")
    if "validate" in verdicts:
        v = verdicts["validate"]
        P(f"  Validation set: {v['verified_overlap_images(tier<=2)']} of {v['images']} images verified-overlapping with another set; "
          "validation scores and best.pt selection are optimistic to that extent.")
    P("  Implication for existing results: any metric measured on images with verified overlap to training data overstates generalisation. "
      "Compare the metrics on the exposed vs non-exposed subsets (image_exposure.csv) before trusting earlier numbers.")
    P("  Use groups_for_group_wise_split.csv to build a group-wise split in a SEPARATE folder in a later step.")

    snap_after = snapshot(dataset)
    unchanged = snap_before == snap_after
    P("\n" + "=" * 76)
    P(f"READ-ONLY CHECK: dataset snapshot before {snap_before[:2]} / after {snap_after[:2]} -> {'UNCHANGED' if unchanged else 'CHANGED (investigate!)'}")
    P("=" * 76)
    out.json("audit_summary.json", {"split_statistics": split_stats, "exposure_by_split_pair": exposure_summary, "verdicts": verdicts,
                                    "reference_path_checks": reference_checks,
                                    "unverified_candidate_pairs_due_to_budget": skipped_for_budget, "geometry_errors": len(geo_errors),
                                    "control_false_positives": f"{ctrl_hit}/{len(ctrl)}", "dataset_unchanged": unchanged,
                                    "unreadable_images": [f"{r['set']}/{r['rel']}" for r in bad]})
    out.path("audit_report.txt").write_text("\n".join(out.lines), encoding="utf-8")
    print("\nAll outputs saved to:", audit_root)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Dataset was not modified.")
    except Exception:
        traceback.print_exc()
        print("\nAudit failed. The dataset was not modified; partial output may exist in audit_outputs/.")
        sys.exit(2)
