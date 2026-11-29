"""
phase1_inspect_project.py  -  READ-ONLY Phase 1 inspection (no training, no edits).

It answers, from the ACTUAL files on disk:
  1. Which folders pdd.yaml really points to, and where their labels are.
  2. Images / labels / persons / empty / missing / malformed in pdd_yolo train and val.
  3. Small / medium / large distribution in ORIGINAL pixels, and how big those people
     become after resizing to 640 / 960 / 1280.
  4. Duplicates and train/val leakage inside pdd_yolo (exact, perceptual hash, filename frames).
  5. How pdd_yolo relates to Post-Disaster-Dataset-main/{train,validate,test} (byte-identical
     matching) and whether any official TEST image is in pdd_yolo or external_eval.
  6. Every training run under training/: arguments, results.csv curves, best-vs-last epoch,
     optimizer-step count, weights present, checkpoint metadata.

Output: a NEW folder  audit_outputs/phase1_<timestamp>/  (report + JSON + CSV). Nothing else is written.

Run (PowerShell, venv active, project folder):
    python phase1_inspect_project.py
Optional:
    python phase1_inspect_project.py --run disaster_rescue_v2-4 --official "Post-Disaster-Dataset-main"
"""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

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


def images_in(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def label_for(img):
    """images/ -> labels/ swap, else a .txt next to the image."""
    parts = list(img.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            c = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
            if c.exists():
                return c
            break
    c = img.with_suffix(".txt")
    return c if c.exists() else None


def md5_dhash(path):
    data = Path(path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    with Image.open(path) as im:
        w, h = im.size
        try:
            im.draft("L", (64, 64))
        except Exception:
            pass
        g = np.asarray(im.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return md5, np.uint64(v), w, h


def parse_labels(lp, w, h):
    boxes, issues, seen = [], Counter(), set()
    if lp is None:
        return None, issues
    for line in Path(lp).read_text(encoding="utf-8", errors="replace").splitlines():
        v = line.split()
        if not v:
            continue
        if len(v) < 5:
            issues["too_few_fields"] += 1
            continue
        try:
            cls = int(float(v[0]))
            xc, yc, bw, bh = map(float, v[1:5])
        except ValueError:
            issues["non_numeric"] += 1
            continue
        if len(v) > 5:
            issues["extra_fields(polygon/conf)"] += 1
        if cls != 0:
            issues["class_id_not_0"] += 1
        if bw <= 0 or bh <= 0:
            issues["zero_or_negative_area"] += 1
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and bw <= 1 and bh <= 1):
            issues["coords_out_of_range"] += 1
            continue
        if xc - bw / 2 < -1e-3 or yc - bh / 2 < -1e-3 or xc + bw / 2 > 1 + 1e-3 or yc + bh / 2 > 1 + 1e-3:
            issues["box_leaves_image"] += 1
        key = (cls, round(xc, 5), round(yc, 5), round(bw, 5), round(bh, 5))
        if key in seen:
            issues["exact_duplicate_box"] += 1
            continue
        seen.add(key)
        boxes.append((cls, bw * w, bh * h))
    return boxes, issues


def q(values):
    if not len(values):
        return {}
    a = np.asarray(values, float)
    return {k: round(float(np.quantile(a, v)), 1) for k, v in (("p05", .05), ("p25", .25), ("p50", .5), ("p75", .75), ("p95", .95))}


def frame_info(stem):
    m = list(re.finditer(r"\d{3,}", stem))
    if not m:
        return None, None
    m = m[-1]
    return stem[:m.start()].rstrip("_") or "_", int(m.group())


# ----------------------------------------------------------------------
def inspect_split(name, folder, imgszs, summary, rows):
    imgs = images_in(folder)
    P(f"\n[{name}] folder: {folder}   ({len(imgs)} images)")
    stats = {"folder": str(folder), "images": len(imgs)}
    recs, issues_total = [], Counter()
    missing = empty = 0
    sizes, side, eff = [], [], {z: [] for z in imgszs}
    cls_counter, dims, fmts = Counter(), Counter(), Counter()
    per_img_boxes, label_dirs = [], Counter()
    for i, p in enumerate(imgs, 1):
        try:
            md5, dh, w, h = md5_dhash(p)
        except Exception as exc:
            P(f"   [warn] unreadable image {p.name}: {exc}")
            continue
        lp = label_for(p)
        label_dirs[str(lp.parent) if lp else "MISSING"] += 1
        boxes, iss = parse_labels(lp, w, h)
        issues_total.update(iss)
        if boxes is None:
            missing += 1
            boxes = []
        elif not boxes:
            empty += 1
        dims[f"{w}x{h}"] += 1
        fmts[p.suffix.lower()] += 1
        for cls, bw, bh in boxes:
            cls_counter[cls] += 1
            s = math.sqrt(bw * bh)
            side.append(s)
            sizes.append(bw * bh)
            for z in imgszs:
                eff[z].append(s * z / max(w, h))
        per_img_boxes.append(len(boxes))
        recs.append({"split": name, "file": str(p), "md5": md5, "dhash": dh, "w": w, "h": h, "n": len(boxes), "stem": p.stem})
        rows.append({"split": name, "file": p.name, "width": w, "height": h, "boxes": len(boxes), "label_file": str(lp) if lp else "MISSING"})
        if i % 200 == 0:
            print(f"   {i}/{len(imgs)}", flush=True)
    nb = len(sizes)
    small = sum(a < SMALL_A for a in sizes)
    med = sum(SMALL_A <= a < MED_A for a in sizes)
    large = sum(a >= MED_A for a in sizes)
    tiny = sum(a < 256 for a in sizes)
    stats.update({
        "labels_found": len(recs) - missing, "missing_labels": missing, "empty_labels": empty, "persons": nb,
        "boxes_per_image": {"mean": round(nb / max(1, len(recs)), 2), "median": statistics.median(per_img_boxes) if per_img_boxes else 0, "max": max(per_img_boxes) if per_img_boxes else 0},
        "label_folders": dict(label_dirs), "class_ids": dict(cls_counter), "dimensions": dict(dims.most_common(8)), "extensions": dict(fmts),
        "issues": dict(issues_total), "sqrt_area_px_quantiles": q(side),
        "small": small, "medium": med, "large": large, "tiny_lt_16x16": tiny,
        "small_pct": round(100 * small / nb, 1) if nb else 0, "medium_pct": round(100 * med / nb, 1) if nb else 0,
        "large_pct": round(100 * large / nb, 1) if nb else 0, "tiny_pct": round(100 * tiny / nb, 1) if nb else 0,
        "effective_size_after_resize": {str(z): {"median_side_px": round(float(np.median(v)), 1) if v else None,
                                                  "pct_lt_8px": round(100 * sum(x < 8 for x in v) / len(v), 1) if v else None,
                                                  "pct_lt_16px": round(100 * sum(x < 16 for x in v) / len(v), 1) if v else None} for z, v in eff.items()},
    })
    P(f"  labels found {stats['labels_found']} | missing {missing} | empty {empty} | persons {nb} | per image {stats['boxes_per_image']}")
    P(f"  label folder(s): {dict(label_dirs)}")
    P(f"  dimensions: {stats['dimensions']} | extensions: {stats['extensions']} | class ids: {stats['class_ids']}")
    P(f"  size classes (original px, area): small<32x32 {small} ({stats['small_pct']}%), medium {med} ({stats['medium_pct']}%), large {large} ({stats['large_pct']}%); tiny<16x16 {tiny} ({stats['tiny_pct']}%)")
    P(f"  box sqrt(area) px quantiles: {stats['sqrt_area_px_quantiles']}")
    for z in imgszs:
        e = stats["effective_size_after_resize"][str(z)]
        P(f"  after resize to {z}: median person side {e['median_side_px']} px | <8 px: {e['pct_lt_8px']}% | <16 px: {e['pct_lt_16px']}%")
    P(f"  annotation issues: {stats['issues'] or 'none'}")
    summary[name] = stats
    return recs


def hamming(h, arr):
    return POP[np.bitwise_xor(arr, h).view(np.uint8).reshape(-1, 8)].sum(axis=1)


def leakage_inside(train, val, window=10):
    P("\n" + "=" * 70 + "\nTRAIN/VAL LEAKAGE INSIDE pdd_yolo (exact, perceptual, filename)\n" + "=" * 70)
    res = {}
    md5_t = defaultdict(list)
    for r in train:
        md5_t[r["md5"]].append(r)
    exact = [(r, md5_t[r["md5"]]) for r in val if r["md5"] in md5_t]
    res["exact_val_images_also_in_train"] = len(exact)
    P(f"  byte-identical: {len(exact)} validation images also exist in train")
    if train and val:
        ht = np.array([r["dhash"] for r in train], dtype=np.uint64)
        near_val, near_train, pairs = set(), set(), 0
        for r in val:
            d = hamming(r["dhash"], ht)
            for j in np.nonzero(d <= 6)[0]:
                pairs += 1
                near_val.add(r["file"])
                near_train.add(train[j]["file"])
        res["dhash<=6_pairs"], res["dhash<=6_unique_val"], res["dhash<=6_unique_train"] = pairs, len(near_val), len(near_train)
        P(f"  perceptual (dHash<=6) val<->train: {pairs} pairs = {len(near_val)} unique val images ({100 * len(near_val) / len(val):.1f}% of val), {len(near_train)} unique train images")
        by_prefix = defaultdict(list)
        for r in train:
            pre, fr = frame_info(r["stem"])
            if fr is not None:
                by_prefix[pre].append((fr, r["file"]))
        nv, nt, fp = set(), set(), 0
        for r in val:
            pre, fr = frame_info(r["stem"])
            if fr is None:
                continue
            for f2, file2 in by_prefix.get(pre, []):
                if abs(f2 - fr) <= window:
                    fp += 1
                    nv.add(r["file"])
                    nt.add(file2)
        res["frame_neighbour_pairs"], res["frame_neighbour_unique_val"], res["frame_neighbour_unique_train"] = fp, len(nv), len(nt)
        P(f"  filename frame neighbours (same prefix, |frame diff|<={window}): {fp} pairs = {len(nv)} unique val images ({100 * len(nv) / len(val):.1f}% of val), {len(nt)} unique train images")
        P("  These are CANDIDATES (hash/filename only). Verified overlap needs the geometric check in the dataset audit script.")
    return res


def map_to_official(pdd_recs, official, external, ext_name):
    P("\n" + "=" * 70 + "\nHOW pdd_yolo RELATES TO Post-Disaster-Dataset-main (byte-identical files)\n" + "=" * 70)
    result = {}
    if not official.is_dir():
        P(f"  official folder not found: {official}")
        return result
    off = {}
    for split, alias in (("train", ("train",)), ("validate", ("validate", "val", "valid")), ("test", ("test",)), ("155real survivor", ("155real survivor",))):
        d = next((c for c in official.iterdir() if c.is_dir() and c.name.lower() in alias), None)
        if d is None:
            P(f"  official split not found: {split}")
            continue
        imgs = images_in(d)
        ann = sum(1 for p in imgs if label_for(p) is not None)
        P(f"  official {split:<18}{len(imgs):>5} images, {ann} with a label file   ({d})")
        hashes = {}
        for p in imgs:
            hashes.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), p.name)
        off[split] = hashes
        result[f"official_{split}"] = {"images": len(imgs), "annotated": ann}
    for name in ("train", "val"):
        rs = [r for r in pdd_recs if r["split"] == name]
        c = {s: sum(1 for r in rs if r["md5"] in h) for s, h in off.items()}
        none = sum(1 for r in rs if not any(r["md5"] in h for h in off.values()))
        P(f"  pdd_yolo/{name} ({len(rs)} images) identical to: " + ", ".join(f"official {s}={n}" for s, n in c.items()) + f", in no official folder={none}")
        result[f"pdd_yolo_{name}_identical_to"] = c
        result[f"pdd_yolo_{name}_not_in_official"] = none
    if "test" in off:
        hit = sum(1 for r in pdd_recs if r["md5"] in off["test"])
        P(f"  >>> pdd_yolo images byte-identical to OFFICIAL TEST images: {hit}  (must be 0)")
        result["pdd_yolo_in_official_test"] = hit
    if external and external.is_dir() and "test" in off:
        ext_hashes = [hashlib.md5(p.read_bytes()).hexdigest() for p in images_in(external)]
        in_train = sum(1 for h in ext_hashes if any(h == r["md5"] for r in pdd_recs))
        P(f"  {ext_name}: {len(ext_hashes)} images; byte-identical to pdd_yolo train/val: {in_train}")
        result["external_eval_images"], result["external_eval_in_pdd_yolo"] = len(ext_hashes), in_train
    return result


def inspect_runs(runs_dir, focus, n_train_images):
    P("\n" + "=" * 70 + "\nTRAINING RUNS\n" + "=" * 70)
    out = {}
    if not runs_dir.is_dir():
        P(f"  training folder not found: {runs_dir}")
        return out
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        info = {"weights": {p.name: p.stat().st_size for p in (run / "weights").glob("*")} if (run / "weights").is_dir() else {}}
        args = {}
        if (run / "args.yaml").exists() and yaml:
            args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")) or {}
        star = "  <== focus run" if run.name == focus else ""
        P(f"\n[{run.name}]{star}")
        P(f"  weights: {info['weights'] or 'none'}")
        if args:
            keys = ["model", "data", "epochs", "patience", "imgsz", "batch", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "cos_lr",
                    "close_mosaic", "mosaic", "mixup", "copy_paste", "scale", "translate", "fliplr", "flipud", "degrees", "hsv_h", "hsv_s", "hsv_v", "freeze", "amp", "seed", "deterministic", "workers", "rect", "multi_scale"]
            P("  args: " + ", ".join(f"{k}={args[k]}" for k in keys if k in args))
            info["args"] = {k: args[k] for k in keys if k in args}
            b = int(args.get("batch", 16))
            accum = max(round(64 / b), 1) if b > 0 else 1
            nb = math.ceil(n_train_images / b) if n_train_images else None
            if nb:
                steps = math.ceil(nb / accum) * int(args.get("epochs", 0))
                P(f"  => with nominal batch 64 the trainer accumulates {accum} batches per optimizer step; ~{math.ceil(nb / accum)} optimizer steps/epoch, ~{steps} steps in total "
                  f"(derived from args and {n_train_images} train images)")
                info["derived_optimizer_steps_total"] = steps
        else:
            P("  args.yaml not found / PyYAML missing")
        rc = run / "results.csv"
        if rc.exists():
            rows = list(csv.DictReader(rc.open(encoding="utf-8")))
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
            f = lambda r, k: float(r[k]) if k in r and r[k] not in ("", "nan") else float("nan")
            fit = [0.1 * f(r, "metrics/mAP50(B)") + 0.9 * f(r, "metrics/mAP50-95(B)") for r in rows]
            if rows:
                bi = int(np.nanargmax(fit))
                vloss = [f(r, "val/box_loss") + f(r, "val/cls_loss") + f(r, "val/dfl_loss") for r in rows]
                tloss = [f(r, "train/box_loss") + f(r, "train/cls_loss") + f(r, "train/dfl_loss") for r in rows]
                m = lambda i: {k: round(f(rows[i], k), 4) for k in ("metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")}
                P(f"  results.csv: {len(rows)} epochs. best-fitness epoch = {rows[bi].get('epoch')} ; last epoch = {rows[-1].get('epoch')}")
                P(f"    best epoch metrics: {m(bi)}")
                P(f"    last epoch metrics: {m(len(rows) - 1)}")
                P(f"    train loss first->last {tloss[0]:.3f}->{tloss[-1]:.3f}; val loss first {vloss[0]:.3f}, min {np.nanmin(vloss):.3f} @epoch {rows[int(np.nanargmin(vloss))].get('epoch')}, last {vloss[-1]:.3f}")
                tail = fit[-10:]
                P(f"    fitness over last 10 epochs: {[round(x, 3) for x in tail]}  (still rising => undertrained; flat/noisy => converged or val too easy)")
                info["results"] = {"epochs": len(rows), "best_epoch": rows[bi].get("epoch"), "best": m(bi), "last": m(len(rows) - 1)}
        else:
            P("  results.csv not found")
        P("  plots/files: " + ", ".join(sorted(p.name for p in run.iterdir() if p.is_file() and p.suffix in (".png", ".jpg")))[:300])
        best = run / "weights" / "best.pt"
        if run.name == focus and best.exists():
            try:
                import torch
                ck = torch.load(best, map_location="cpu", weights_only=False)
                model = ck.get("model") or ck.get("ema")
                n_par = sum(p.numel() for p in model.parameters()) if model is not None else None
                P(f"  checkpoint: epoch={ck.get('epoch')} best_fitness={ck.get('best_fitness')} date={ck.get('date')} version={ck.get('version')} "
                  f"params={n_par} names={getattr(model, 'names', None)} has_optimizer_state={ck.get('optimizer') is not None}")
                ta = ck.get("train_args") or {}
                P(f"  checkpoint train_args: imgsz={ta.get('imgsz')} epochs={ta.get('epochs')} batch={ta.get('batch')} data={ta.get('data')}")
                info["checkpoint"] = {"epoch": ck.get("epoch"), "best_fitness": ck.get("best_fitness"), "params": n_par, "has_optimizer_state": ck.get("optimizer") is not None}
            except Exception as exc:
                P(f"  [checkpoint metadata not read: {type(exc).__name__}: {exc}]")
        out[run.name] = info
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default=str(PROJECT / "pdd.yaml"))
    ap.add_argument("--run", default="disaster_rescue_v2-4")
    ap.add_argument("--official", default=str(PROJECT / "Post-Disaster-Dataset-main"))
    ap.add_argument("--external", default=str(PROJECT / "external_eval" / "images"))
    args = ap.parse_args()

    out_dir = PROJECT / "audit_outputs" / f"phase1_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=False)
    summary = {}
    P("=" * 70 + "\nPHASE 1 PROJECT INSPECTION (read-only)\n" + "=" * 70)
    P(f"Project: {PROJECT}\nOutput : {out_dir}")

    ypath = Path(args.yaml)
    if not ypath.is_file() or yaml is None:
        P(f"ERROR: cannot read {ypath} (missing file or PyYAML)")
        sys.exit(1)
    cfg = yaml.safe_load(ypath.read_text(encoding="utf-8"))
    root = Path(str(cfg.get("path", "")))
    tr, va = root / str(cfg.get("train")), root / str(cfg.get("val"))
    P(f"\npdd.yaml: path={cfg.get('path')} train={cfg.get('train')} val={cfg.get('val')} names={cfg.get('names')}")
    P(f"  resolved train images: {tr}  exists={tr.is_dir()}\n  resolved val images  : {va}  exists={va.is_dir()}")
    summary["yaml"] = {"path": str(root), "train": str(tr), "val": str(va), "names": cfg.get("names")}
    if not tr.is_dir() or not va.is_dir():
        P("ERROR: yaml folders do not exist; fix the path before anything else.")
        sys.exit(1)

    rows = []
    P("\n" + "=" * 70 + "\nDATASET USED FOR TRAINING (the folders pdd.yaml points to)\n" + "=" * 70)
    recs_t = inspect_split("train", tr, (640, 960, 1280), summary, rows)
    recs_v = inspect_split("val", va, (640, 960, 1280), summary, rows)
    summary["leakage_inside_pdd_yolo"] = leakage_inside(recs_t, recs_v)
    summary["official_mapping"] = map_to_official(recs_t + recs_v, Path(args.official), Path(args.external), "external_eval")
    summary["runs"] = inspect_runs(PROJECT / "training", args.run, len(recs_t))

    (out_dir / "phase1_report.txt").write_text("\n".join(LINES), encoding="utf-8")
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    with open(out_dir / "pdd_yolo_per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["split"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved report, JSON and CSV to: {out_dir}")


if __name__ == "__main__":
    main()
