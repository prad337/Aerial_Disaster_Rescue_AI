"""
dataset_provenance_check.py  -  READ-ONLY provenance and split-integrity investigation.

Nothing is trained, edited, moved, renamed, deleted, relabelled or merged.
All output goes to a NEW folder: audit_outputs/provenance_<timestamp>/

It builds on the output of dataset_audit.py (it reads the latest
audit_outputs/dataset_audit_* folder, or the one given with --audit-dir).

What it does
  A. Provenance scan: README/YAML/JSON/CSV/TXT documentation files, archives (+ Windows
     "Zone.Identifier" download info if present), file timestamps, image metadata (EXIF / PNG text).
  B. Naming-convention analysis: which filename patterns exist, sequence IDs, frame numbers,
     crop IDs, sampling stride, and WHICH SPLITS EACH SEQUENCE APPEARS IN.
  C/D. Pixel-level inspection of a stratified, seeded sample of flagged pairs for:
        p70 train vs test | p70 train vs val | PDD train vs external test | PDD train vs PDD val
     plus RANDOM CONTROL pairs from the same splits, using:
        MD5, ORB feature matching + RANSAC homography (same scene? shift? zoom/crop?),
        post-alignment pixel difference, and PROJECTION OF GROUND-TRUTH BOXES from image A onto
        image B (how many annotated people are the same people?).
     Side-by-side montage images are saved so you can look at them yourself.
  F. UNIQUE-image counts (not pair counts) per split, plus connected-component "clusters"
     that span splits.

Run (PowerShell, project folder, venv active):
  python dataset_provenance_check.py
Options:
  --audit-dir audit_outputs\\dataset_audit_20261115_204351
  --pairs-per-category 12 --controls-per-category 6 --seed 42
  --archive-dirs "C:\\Users\\PRADEEP\\Downloads"
"""

import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.ExifTags import TAGS

PROJECT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
DOC_EXTENSIONS = {".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".xml", ".cfg", ".ini", ".rst", ".pdf", ".docx"}
ARCHIVE_EXTENSIONS = {".zip", ".rar", ".7z", ".tar", ".gz"}

P_SEQ_FRAME = re.compile(r"^(?P<seq>[A-Za-z0-9]+?)_frame(?P<frame>\d+)$")
P_PDD = re.compile(r"^(?P<seq>\d{2}(?:_\d{2})?)_(?P<frame>\d{3,5})(?:_(?P<crop>\d+))?$")

CATEGORIES = [
    ("p70_70_percent_train", "p70_70_percent_test"),
    ("p70_70_percent_train", "p70_70_percent_val"),
    ("pdd_train", "external_test"),
    ("pdd_train", "pdd_val"),
]


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def read_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def latest_audit_dir():
    base = PROJECT / "audit_outputs"
    found = sorted(base.glob("dataset_audit_*")) if base.is_dir() else []
    return found[-1] if found else None


def label_path_for(image_path):
    parts = list(Path(image_path).parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return None


def read_boxes_px(image_path, width, height):
    lp = label_path_for(image_path)
    boxes = []
    if lp is None or not lp.exists():
        return boxes
    for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        try:
            _, xc, yc, w, h = map(float, v[:5])
        except ValueError:
            continue
        boxes.append(((xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height))
    return boxes


def family_of(set_name):
    return "p70" if set_name.startswith("p70_") else "pdd"


def parse_stem(stem):
    m = P_SEQ_FRAME.match(stem)
    if m:
        return "seq_frame", m.group("seq"), int(m.group("frame")), None
    m = P_PDD.match(stem)
    if m:
        return "pdd_seq_frame", m.group("seq"), int(m.group("frame")), m.group("crop")
    return "unmatched", None, None, None


# ----------------------------------------------------------------------
# A. Provenance scan
# ----------------------------------------------------------------------
def scan_documentation(roots, report):
    report("\n" + "=" * 72)
    report("A1. DOCUMENTATION / METADATA FILES FOUND IN DATASET FOLDERS")
    report("=" * 72)
    seen = 0
    for root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() in IMAGE_EXTENSIONS:
                continue
            if p.suffix.lower() == ".txt" and any(part.lower() == "labels" for part in p.parts):
                continue  # YOLO label files, not documentation
            if p.suffix.lower() in DOC_EXTENSIONS or p.name.lower().startswith(("readme", "license", "citation")):
                seen += 1
                st = p.stat()
                report(f"\n- {p}  ({st.st_size} bytes, modified {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))})")
                if p.suffix.lower() in {".md", ".txt", ".yaml", ".yml", ".json", ".csv", ".xml", ".cfg", ".ini", ".rst"} and st.st_size <= 200_000:
                    try:
                        text = p.read_text(encoding="utf-8", errors="replace").splitlines()
                        for line in text[:40]:
                            report("    | " + line[:160])
                        if len(text) > 40:
                            report(f"    | ... ({len(text) - 40} more lines)")
                    except Exception as exc:
                        report(f"    (could not read: {exc})")
    if seen == 0:
        report("  NONE. No README, licence, citation, YAML or other documentation was found in the dataset folders.")


def read_zone_identifier(path):
    try:
        with open(f"{path}:Zone.Identifier", "r", encoding="utf-8", errors="replace") as f:
            return f.read().strip().replace("\r", "")
    except Exception:
        return None


def scan_archives(dirs, report):
    report("\n" + "=" * 72)
    report("A2. ARCHIVES (original downloads) AND WINDOWS DOWNLOAD INFORMATION")
    report("=" * 72)
    found = 0
    for d in dirs:
        d = Path(d)
        if not d.is_dir():
            report(f"  [skip] not a folder: {d}")
            continue
        for p in sorted(d.glob("*")):
            if p.is_file() and p.suffix.lower() in ARCHIVE_EXTENSIONS:
                low = p.name.lower()
                if not any(k in low for k in ("percent", "70", "pdd", "disaster", "dataset", "survivor", "tiny", "person", "aerial")):
                    continue
                found += 1
                st = p.stat()
                report(f"\n- {p}  ({st.st_size / 1e6:.1f} MB, modified {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))})")
                zi = read_zone_identifier(p)
                report("    Zone.Identifier: " + (zi.replace("\n", " | ") if zi else "not available (not Windows/NTFS, or stripped)"))
                if p.suffix.lower() == ".zip":
                    try:
                        with zipfile.ZipFile(p) as z:
                            names = z.namelist()
                            report(f"    zip entries: {len(names)}; first: {names[:5]}")
                            docs = [n for n in names if Path(n).suffix.lower() in DOC_EXTENSIONS and "labels" not in n.lower()]
                            report(f"    documentation-like entries: {docs[:10] if docs else 'none'}")
                    except Exception as exc:
                        report(f"    (cannot open zip: {exc})")
    if found == 0:
        report("  No matching archives found in the searched folders (use --archive-dirs to point at where you saved the download).")


def scan_metadata(per_image, report, rng):
    report("\n" + "=" * 72)
    report("A3. IMAGE METADATA (EXIF / PNG text) AND FILE TIMESTAMPS, sampled per split")
    report("=" * 72)
    by_set = defaultdict(list)
    for r in per_image:
        by_set[r["set"]].append(r)
    for set_name, rows in by_set.items():
        sample = rng.sample(rows, min(25, len(rows)))
        keys = Counter()
        examples = {}
        mtimes = []
        for r in sample:
            p = Path(r["file"])
            try:
                mtimes.append(p.stat().st_mtime)
                with Image.open(p) as im:
                    exif = im.getexif()
                    for tag_id, val in exif.items():
                        tag = TAGS.get(tag_id, str(tag_id))
                        if tag in {"Make", "Model", "Software", "DateTime", "DateTimeOriginal", "GPSInfo"}:
                            keys[tag] += 1
                            examples.setdefault(tag, str(val)[:60])
                    for k, v in (im.info or {}).items():
                        if isinstance(k, str) and k.lower() in {"software", "comment", "description", "author", "source", "creation time", "dpi", "gamma"}:
                            keys[f"info:{k}"] += 1
                            examples.setdefault(f"info:{k}", str(v)[:60])
            except Exception:
                pass
        span = ""
        if mtimes:
            span = f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(min(mtimes)))} .. {time.strftime('%Y-%m-%d %H:%M', time.localtime(max(mtimes)))}"
        report(f"\n[{set_name}] sampled {len(sample)} files; file modified-time range: {span}")
        if keys:
            for k, c in keys.items():
                report(f"    {k}: present in {c}/{len(sample)}   e.g. {examples[k]}")
        else:
            report("    no EXIF/PNG text metadata found (metadata has been stripped or never existed)")


# ----------------------------------------------------------------------
# B. Naming convention and sequence/split structure
# ----------------------------------------------------------------------
def analyse_naming(per_image, report, out_dir, rng):
    report("\n" + "=" * 72)
    report("B. FILENAME CONVENTION AND SEQUENCE / SPLIT STRUCTURE")
    report("=" * 72)
    by_set = defaultdict(list)
    for r in per_image:
        kind, seq, frame, crop = parse_stem(r["stem"])
        r["_kind"], r["_seq"], r["_frame"], r["_crop"] = kind, seq, frame, crop
        by_set[r["set"]].append(r)

    naming = {}
    for set_name, rows in by_set.items():
        kinds = Counter(r["_kind"] for r in rows)
        examples = [r["stem"] for r in rows[:5]] + [r["stem"] for r in rng.sample(rows, min(5, len(rows)))]
        naming[set_name] = {"pattern_counts": dict(kinds), "examples": examples}
        report(f"\n[{set_name}] images={len(rows)}  pattern counts={dict(kinds)}")
        report(f"    examples: {examples}")
        unmatched = [r["stem"] for r in rows if r["_kind"] == "unmatched"][:8]
        if unmatched:
            report(f"    UNMATCHED stems (convention unknown): {unmatched}")
    report("\n  Patterns used: seq_frame = '<seq>_frame<digits>' (e.g. 307_frame00770);")
    report("                 pdd_seq_frame = '<2digit>[_<2digit>]_<3-5digit frame>[_<crop>]' (e.g. 05_01_0538_4).")
    report("  A sequence ID is only a GUESS at a video/source ID: filenames alone cannot prove it.")

    # sequence -> split matrix
    matrix = {}
    for set_name, rows in by_set.items():
        fam = family_of(set_name)
        for r in rows:
            if r["_seq"] is None:
                continue
            key = (fam, r["_seq"])
            matrix.setdefault(key, defaultdict(list))[set_name].append(r["_frame"])

    matrix_rows = []
    for (fam, seq), per_set in sorted(matrix.items()):
        row = {"family": fam, "sequence": seq, "n_splits": len(per_set)}
        for s, frames in per_set.items():
            row[s] = len(frames)
        sets_here = sorted(per_set)
        gaps = []
        for i in range(len(sets_here)):
            for j in range(i + 1, len(sets_here)):
                fa, fb = per_set[sets_here[i]], per_set[sets_here[j]]
                gaps.append(min(abs(a - b) for a in fa for b in fb))
        row["min_cross_split_frame_gap"] = min(gaps) if gaps else ""
        matrix_rows.append(row)
    all_cols = ["family", "sequence", "n_splits", "min_cross_split_frame_gap"] + sorted({k for r in matrix_rows for k in r if k not in {"family", "sequence", "n_splits", "min_cross_split_frame_gap"}})
    with open(out_dir / "sequence_split_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_cols)
        w.writeheader()
        for r in matrix_rows:
            w.writerow(r)

    report("\n  Sequence/split structure (how were the splits made?)")
    structure = {}
    for fam in ("p70", "pdd"):
        fam_rows = [r for r in matrix_rows if r["family"] == fam]
        if not fam_rows:
            continue
        spanning = [r for r in fam_rows if r["n_splits"] > 1]
        report(f"   [{fam}] sequences: {len(fam_rows)};  appearing in >=2 splits: {len(spanning)}")
        structure[fam] = {"sequences": len(fam_rows), "spanning_multiple_splits": len(spanning)}
        if spanning:
            gaps = [r["min_cross_split_frame_gap"] for r in spanning if r["min_cross_split_frame_gap"] != ""]
            if gaps:
                report(f"        min cross-split frame gap per spanning sequence: median {statistics.median(gaps)}, min {min(gaps)}, max {max(gaps)}")
        else:
            report("        every sequence lives in exactly ONE split -> split appears to have been made by sequence.")
        # which split's images belong to sequences that also appear elsewhere
        for set_name, rows in by_set.items():
            if family_of(set_name) != fam:
                continue
            seqs_here = [r for r in rows if r["_seq"] is not None]
            if not seqs_here:
                continue
            exposed = 0
            for r in seqs_here:
                other_splits = set(matrix[(fam, r["_seq"])].keys()) - {set_name}
                if other_splits:
                    exposed += 1
            report(f"        {set_name}: {exposed}/{len(seqs_here)} images ({100 * exposed / len(seqs_here):.1f}%) belong to a sequence ID that also appears in another split")
            structure[fam][set_name] = {"images_in_sequences_shared_with_other_splits": exposed, "images_with_parsed_sequence": len(seqs_here)}

    # sampling stride
    report("\n  Frame sampling stride within each (set, sequence): most common gap between consecutive frame numbers")
    for set_name, rows in by_set.items():
        gaps = Counter()
        per_seq = defaultdict(list)
        for r in rows:
            if r["_seq"] is not None:
                per_seq[r["_seq"]].append(r["_frame"])
        for frames in per_seq.values():
            fs = sorted(set(frames))
            for a, b in zip(fs, fs[1:]):
                gaps[b - a] += 1
        if gaps:
            report(f"   {set_name:<24}gap histogram (top 6): {gaps.most_common(6)}")

    (out_dir / "naming_convention.json").write_text(json.dumps({"naming": naming, "structure": structure}, indent=2), encoding="utf-8")
    return by_set


# ----------------------------------------------------------------------
# F. Unique image counts and clusters
# ----------------------------------------------------------------------
class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def unique_counts(pairs, summaries, report, out_dir):
    report("\n" + "=" * 72)
    report("F. UNIQUE IMAGES INVOLVED IN CROSS-SPLIT MATCHES (not pair counts)")
    report("=" * 72)
    cross = [p for p in pairs if p["set_b"] and p["set_a"] != p["set_b"]]
    groups = {
        "near_dhash": lambda t: t in {"near_dhash", "exact_md5"},
        "frame_heuristic": lambda t: t.startswith("neighbouring_frame") or t == "same_frame_number_different_set",
        "any_flag": lambda t: True,
    }
    result = {}
    report(f"  total cross-split flagged PAIRS in CSV: {len(cross)}")
    for gname, pred in groups.items():
        sub = [p for p in cross if pred(p["type"])]
        by_pair = defaultdict(list)
        for p in sub:
            by_pair[tuple(sorted((p["set_a"], p["set_b"])))].append(p)
        report(f"\n  Flag type: {gname}   (pairs: {len(sub)})")
        result[gname] = {}
        for (sa, sb), plist in sorted(by_pair.items(), key=lambda x: -len(x[1])):
            ua = {p["file_a"] if p["set_a"] == sa else p["file_b"] for p in plist}
            ub = {p["file_b"] if p["set_b"] == sb else p["file_a"] for p in plist}
            na = summaries.get(sa, {}).get("images", "?")
            nb = summaries.get(sb, {}).get("images", "?")
            report(f"    {sa} <-> {sb}: {len(plist)} pairs -> {len(ua)} unique images in {sa} (of {na}), {len(ub)} unique images in {sb} (of {nb})")
            result[gname][f"{sa}<->{sb}"] = {"pairs": len(plist), "unique_a": len(ua), "unique_b": len(ub), "split_a_size": na, "split_b_size": nb}

    dsu = DSU()
    for p in cross:
        dsu.union((p["set_a"], p["file_a"]), (p["set_b"], p["file_b"]))
    comps = defaultdict(list)
    for node in list(dsu.p):
        comps[dsu.find(node)].append(node)
    spanning = [c for c in comps.values() if len({n[0] for n in c}) > 1]
    sizes = [len(c) for c in spanning]
    report(f"\n  Connected clusters of flagged images that span >=2 splits: {len(spanning)}")
    if sizes:
        report(f"    cluster size: median {statistics.median(sizes)}, max {max(sizes)}; total unique images in these clusters: {sum(sizes)}")
        per_split = Counter(n[0] for c in spanning for n in c)
        for s, c in sorted(per_split.items()):
            total = summaries.get(s, {}).get("images", "?")
            report(f"    unique images of {s} inside spanning clusters: {c} of {total}")
        result["spanning_clusters"] = {"count": len(spanning), "per_split_unique_images": dict(per_split)}
    (out_dir / "unique_counts.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return cross


# ----------------------------------------------------------------------
# C/D. Pixel-level pair inspection
# ----------------------------------------------------------------------
def prep_gray(path, max_side=1280):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None, None, None
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    return img, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), scale


def box_iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def analyse_pair(rec_a, rec_b, orb, bf):
    out = {"error": ""}
    img_a, ga, sa = prep_gray(rec_a["file"])
    img_b, gb, sb = prep_gray(rec_b["file"])
    if img_a is None or img_b is None:
        out["error"] = "unreadable_image"
        out["classification"] = "error"
        return out, None, None, None, None, None
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]
    out["same_md5"] = rec_a["md5"] == rec_b["md5"]
    out["size_a"], out["size_b"] = f"{wa}x{ha}", f"{wb}x{hb}"

    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    good = []
    if da is not None and db is not None and len(ka) >= 8 and len(kb) >= 8:
        for pair in bf.knnMatch(da, db, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
    out["good_matches"] = len(good)
    H = None
    inliers = 0
    if len(good) >= 8:
        src = np.float32([ka[m.queryIdx].pt for m in good]) / sa
        dst = np.float32([kb[m.trainIdx].pt for m in good]) / sb
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
    out["inliers"] = inliers
    out["inlier_ratio"] = round(inliers / len(good), 3) if good else 0.0

    scale = shift = overlap = mad = None
    mapped_total = visible = matched50 = 0
    projected = []
    boxes_a = read_boxes_px(rec_a["file"], wa, ha)
    boxes_b = read_boxes_px(rec_b["file"], wb, hb)
    if H is not None and inliers >= 12:
        det = H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]
        scale = float(np.sqrt(abs(det)) / max(abs(H[2, 2]), 1e-9))
        c = H @ np.array([wa / 2, ha / 2, 1.0])
        c = c[:2] / c[2]
        shift = float(np.hypot(c[0] - wb / 2, c[1] - hb / 2))
        half_a = cv2.resize(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (wa // 2, ha // 2), interpolation=cv2.INTER_AREA)
        half_b = cv2.resize(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (wb // 2, hb // 2), interpolation=cv2.INTER_AREA)
        S = np.diag([0.5, 0.5, 1.0])
        M = S @ H @ np.linalg.inv(S)
        warped = cv2.warpPerspective(half_a, M, (half_b.shape[1], half_b.shape[0]))
        valid = cv2.warpPerspective(np.ones_like(half_a), M, (half_b.shape[1], half_b.shape[0])) > 0
        overlap = float(valid.mean())
        if valid.any():
            mad = float(np.abs(warped.astype(np.float32) - half_b.astype(np.float32))[valid].mean())
        for (x1, y1, x2, y2) in boxes_a:
            pts = np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]])
            tp = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
            pb = (float(tp[:, 0].min()), float(tp[:, 1].min()), float(tp[:, 0].max()), float(tp[:, 1].max()))
            cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            if 0 <= cx < wb and 0 <= cy < hb:
                visible += 1
                projected.append(pb)
                if boxes_b and max(box_iou(pb, bb) for bb in boxes_b) >= 0.5:
                    matched50 += 1
    out["scale_a_to_b"] = round(scale, 3) if scale is not None else ""
    out["center_shift_px"] = round(shift, 1) if shift is not None else ""
    out["overlap_fraction_of_b"] = round(overlap, 3) if overlap is not None else ""
    out["aligned_mean_abs_diff"] = round(mad, 2) if mad is not None else ""
    out["gt_boxes_a"], out["gt_boxes_b"] = len(boxes_a), len(boxes_b)
    out["a_boxes_landing_inside_b"] = visible
    out["a_boxes_matching_b_boxes_iou50"] = matched50

    # Classification (heuristic; confirm with the montage images)
    if out["same_md5"]:
        cls = "exact_duplicate_file"
    elif inliers >= 25 and out["inlier_ratio"] >= 0.3:
        if shift is not None and shift < 3 and abs(scale - 1) < 0.01 and mad is not None and mad < 4:
            cls = "near_identical_same_view"
        elif abs(scale - 1) <= 0.12:
            cls = "same_scene_shifted_view (overlapping / adjacent footage)"
        else:
            cls = "same_scene_different_scale (crop or zoom of same area)"
    elif inliers >= 12:
        cls = "weak_geometric_match (inspect montage)"
    else:
        cls = "no_geometric_match (visually similar but unrelated, or too little texture)"
    out["classification"] = cls
    return out, img_a, img_b, boxes_a + [], projected, boxes_b


def make_montage(img_a, img_b, boxes_a, boxes_b, projected, title_lines, path):
    def fit(img, w=960):
        s = w / img.shape[1]
        return cv2.resize(img, (w, int(img.shape[0] * s))), s

    pa, sa = fit(img_a)
    pb, sb = fit(img_b)
    for (x1, y1, x2, y2) in boxes_a:
        cv2.rectangle(pa, (int(x1 * sa), int(y1 * sa)), (int(x2 * sa), int(y2 * sa)), (0, 255, 0), 2)
    for (x1, y1, x2, y2) in boxes_b:
        cv2.rectangle(pb, (int(x1 * sb), int(y1 * sb)), (int(x2 * sb), int(y2 * sb)), (0, 255, 0), 2)
    for (x1, y1, x2, y2) in projected:
        cv2.rectangle(pb, (int(x1 * sb), int(y1 * sb)), (int(x2 * sb), int(y2 * sb)), (0, 215, 255), 1)
    h = max(pa.shape[0], pb.shape[0])
    canvas = np.full((h + 70, pa.shape[1] + pb.shape[1], 3), 30, np.uint8)
    canvas[70:70 + pa.shape[0], :pa.shape[1]] = pa
    canvas[70:70 + pb.shape[0], pa.shape[1]:] = pb
    for i, line in enumerate(title_lines[:3]):
        cv2.putText(canvas, line[:150], (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])


def pick_pairs(candidates, n, rng):
    """Spread picks over both flag types and over the distance range."""
    if len(candidates) <= n:
        return list(candidates)
    by_type = defaultdict(list)
    for c in candidates:
        by_type["dhash" if c["type"].startswith(("near_dhash", "exact_md5")) else "frame"].append(c)
    picks = []
    per = max(1, n // max(1, len(by_type)))
    for t, lst in by_type.items():
        lst = sorted(lst, key=lambda c: float(c["distance"]) if c["distance"] != "" else 0)
        idx = np.linspace(0, len(lst) - 1, min(per, len(lst))).round().astype(int)
        picks.extend(lst[i] for i in sorted(set(idx)))
    remaining = [c for c in candidates if c not in picks]
    rng.shuffle(remaining)
    picks.extend(remaining[: max(0, n - len(picks))])
    return picks[:n]


def inspect_pairs(cross, index, per_set_rows, args, out_dir, report, rng):
    report("\n" + "=" * 72)
    report("C/D. PIXEL-LEVEL INSPECTION OF SAMPLED PAIRS (and random controls)")
    report("=" * 72)
    mont_dir = out_dir / "pair_montages"
    mont_dir.mkdir(exist_ok=True)
    orb = cv2.ORB_create(nfeatures=3000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    flagged_keys = {frozenset(((p["set_a"], p["file_a"]), (p["set_b"], p["file_b"]))) for p in cross}
    rows_out = []
    counter = 0

    for sa, sb in CATEGORIES:
        cands = []
        merged = {}
        for p in cross:
            if {p["set_a"], p["set_b"]} != {sa, sb}:
                continue
            q = dict(p)
            if q["set_a"] != sa:  # orient so that A is always the first set of the category
                q["set_a"], q["set_b"], q["file_a"], q["file_b"] = q["set_b"], q["set_a"], q["file_b"], q["file_a"]
            key = (q["file_a"], q["file_b"])
            if key in merged:
                merged[key]["type"] += "+" + q["type"]
                continue
            merged[key] = q
            cands.append(q)
        label = f"{sa} vs {sb}"
        report(f"\n--- {label}: {len(cands)} flagged pairs in CSV; inspecting up to {args.pairs_per_category} + {args.controls_per_category} random controls")
        selected = [("flagged", p) for p in pick_pairs(cands, args.pairs_per_category, rng)]
        if sa in per_set_rows and sb in per_set_rows:
            tries = 0
            controls = []
            while len(controls) < args.controls_per_category and tries < 200:
                tries += 1
                ra, rb = rng.choice(per_set_rows[sa]), rng.choice(per_set_rows[sb])
                if frozenset(((sa, ra["rel"]), (sb, rb["rel"]))) in flagged_keys:
                    continue
                controls.append(("random_control", {"type": "random_control", "set_a": sa, "file_a": ra["rel"], "set_b": sb, "file_b": rb["rel"], "distance": ""}))
            selected += controls
        else:
            report("    (one of these sets is missing from per_image.csv; skipped)")
            continue

        class_counts = Counter()
        for kind, p in selected:
            ra = index.get((p["set_a"], p["file_a"]))
            rb = index.get((p["set_b"], p["file_b"]))
            if ra is None or rb is None:
                continue
            counter += 1
            res = analyse_pair(ra, rb, orb, bf)
            info = res[0]
            row = {"category": label, "sample_kind": kind, "flag_type": p["type"], "hash_or_frame_distance": p["distance"],
                   "set_a": p["set_a"], "file_a": p["file_a"], "set_b": p["set_b"], "file_b": p["file_b"]}
            row.update(info)
            if info.get("error"):
                rows_out.append(row)
                continue
            _, img_a, img_b, boxes_a, projected, boxes_b = res
            mpath = mont_dir / f"{counter:03d}_{kind}_{Path(p['file_a']).stem}__{Path(p['file_b']).stem}.jpg"
            make_montage(img_a, img_b, boxes_a, boxes_b, projected,
                         [f"[{label}] {kind} / {p['type']} / d={p['distance']}", f"A={p['set_a']}/{p['file_a']}   B={p['set_b']}/{p['file_b']}",
                          f"{info['classification']} | inliers={info['inliers']} scale={info['scale_a_to_b']} shift={info['center_shift_px']}px "
                          f"A-boxes matching B-boxes={info['a_boxes_matching_b_boxes_iou50']}/{info['a_boxes_landing_inside_b']}"], mpath)
            row["montage"] = str(mpath.relative_to(out_dir))
            rows_out.append(row)
            class_counts[(kind, info["classification"])] += 1
            report(f"    {kind:<15}{Path(p['file_a']).name:<28}{Path(p['file_b']).name:<28}{info['classification']:<66}"
                   f"inl={info['inliers']:<4}boxes {info['a_boxes_matching_b_boxes_iou50']}/{info['a_boxes_landing_inside_b']}")
        report("    summary: " + "; ".join(f"{k[0]}:{k[1].split(' ')[0]}={v}" for k, v in sorted(class_counts.items())))

    if rows_out:
        fields = []
        for r in rows_out:
            for k in r:
                if k not in fields:
                    fields.append(k)
        with open(out_dir / "pair_analysis.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
    return rows_out


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("--pairs-per-category", type=int, default=12)
    ap.add_argument("--controls-per-category", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--archive-dirs", nargs="*", default=[str(Path.home() / "Downloads"), str(PROJECT)])
    args = ap.parse_args()

    audit_dir = Path(args.audit_dir) if args.audit_dir else latest_audit_dir()
    if audit_dir is None or not audit_dir.is_dir():
        print("ERROR: no audit folder found. Run dataset_audit.py first or pass --audit-dir.")
        sys.exit(1)
    if not audit_dir.is_absolute():
        audit_dir = PROJECT / audit_dir
    per_image = read_csv(audit_dir / "per_image.csv")
    pairs = read_csv(audit_dir / "duplicate_and_leakage_pairs.csv")
    summaries = json.loads((audit_dir / "set_summaries.json").read_text(encoding="utf-8"))
    if not per_image:
        print("ERROR: per_image.csv is empty or missing in", audit_dir)
        sys.exit(1)

    rng = random.Random(args.seed)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT / "audit_outputs" / f"provenance_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    lines = []

    def report(text=""):
        lines.append(text)
        print(text)

    (out_dir / "config.json").write_text(json.dumps({"audit_dir": str(audit_dir), "seed": args.seed,
                                                     "pairs_per_category": args.pairs_per_category,
                                                     "controls_per_category": args.controls_per_category}, indent=2), encoding="utf-8")
    report("=" * 72)
    report("PROVENANCE AND SPLIT-INTEGRITY INVESTIGATION (read-only)")
    report("=" * 72)
    report(f"Audit input : {audit_dir}")
    report(f"Output      : {out_dir}")
    report(f"Sets in audit: {sorted(summaries)}")

    for r in per_image:
        r["width"], r["height"] = int(r["width"]), int(r["height"])
    index = {(r["set"], r["rel"]): r for r in per_image}
    per_set_rows = defaultdict(list)
    for r in per_image:
        per_set_rows[r["set"]].append(r)

    roots = [PROJECT / "dataset", PROJECT / "pdd_yolo", PROJECT / "external_eval", PROJECT / "Post-Disaster-Dataset-main"]
    scan_documentation(roots, report)
    scan_archives(args.archive_dirs, report)
    scan_metadata(per_image, report, rng)
    analyse_naming(per_image, report, out_dir, rng)
    cross = unique_counts(pairs, summaries, report, out_dir)
    inspect_pairs(cross, index, per_set_rows, args, out_dir, report, rng)

    report("\n" + "=" * 72)
    report("HOW TO READ THIS")
    report("=" * 72)
    report("  * 'same_scene_shifted_view' / 'near_identical_same_view' between splits = overlapping footage; a model")
    report("    that trained on A has effectively seen B's scene. The yellow boxes in the montages are A's people")
    report("    projected onto B: if they land on B's green boxes, the SAME people are annotated in both splits.")
    report("  * Compare against the random_control rows: they show how often unrelated images from the same")
    report("    source get a geometric match by chance (should be ~0).")
    report("  * Classification is a heuristic. Open pair_montages/*.jpg and confirm visually before concluding.")
    report("  * Filenames and pixels can show overlapping footage; they cannot prove the original video/source.")
    (out_dir / "provenance_report.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved:", out_dir)


if __name__ == "__main__":
    main()
