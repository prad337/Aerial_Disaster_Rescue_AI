"""
Phase 3 small-object evaluation: controlled V2 vs V3 comparison.

Evaluates both checkpoints on the same verified-only validation images.
- imgsz=960
- confidence=0.25
- NMS IoU=0.50
- detection matching IoU=0.50
- person class only

Object size is categorized by ORIGINAL IMAGE bounding-box area using COCO
conventions: small < 32^2 px^2, medium 32^2..96^2 px^2, large > 96^2 px^2.
The script prints the resulting GT counts so they can be checked against
the dataset audit before interpreting size-stratified results.

This is validation analysis, NOT official test-set evaluation.
"""

from pathlib import Path
from collections import defaultdict
import csv
import gc
import json
import sys

try:
    import torch
    from PIL import Image
    from ultralytics import YOLO
except Exception as exc:
    print("Missing dependency:", repr(exc))
    print("Activate the project venv and ensure ultralytics, torch and pillow are installed.")
    raise

ROOT = Path(__file__).resolve().parents[2]
VAL_LIST = ROOT / "verified_only_val.txt"

MODELS = {
    "V2_baseline": ROOT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt",
    "V3_finetuned": ROOT / "training" / "disaster_rescue_v3_finetune_960" / "weights" / "best.pt",
}

IMGSZ = 960
CONF = 0.25
NMS_IOU = 0.50
MATCH_IOU = 0.50
DEVICE = 0
MAX_DET = 300

# COCO-style object area thresholds, measured on the original image.
SMALL_MAX_AREA = 32 * 32
MEDIUM_MAX_AREA = 96 * 96
SIZE_NAMES = ("small", "medium", "large")

EXPECTED_VAL_GT = {"small": 34, "medium": 146, "large": 252}


def label_path_for(image_path: Path) -> Path:
    parts = list(image_path.parts)
    image_positions = [i for i, part in enumerate(parts) if part.lower() == "images"]
    if not image_positions:
        raise ValueError(f"Cannot find an 'images' folder in path: {image_path}")
    parts[image_positions[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def categorize_area(area: float) -> str:
    if area < SMALL_MAX_AREA:
        return "small"
    if area <= MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def load_ground_truth(image_path: Path):
    label_path = label_path_for(image_path)
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing label file: {label_path}")

    with Image.open(image_path) as im:
        width, height = im.size

    objects = []
    for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed YOLO label {label_path}:{line_no}: {line}")
        cls, xc, yc, bw, bh = map(float, fields)
        if int(cls) != 0:
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Invalid normalized box {label_path}:{line_no}: {line}")

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        objects.append({
            "box": [x1, y1, x2, y2],
            "area": area,
            "size": categorize_area(area),
        })
    return objects


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_one_model(model_name, checkpoint, image_paths, gt_by_image, out_dir):
    print(f"\nLoading {model_name}: {checkpoint}")
    model = YOLO(str(checkpoint))

    counts = {
        "overall": {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0},
        **{name: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "pred": 0}
           for name in SIZE_NAMES},
    }
    per_image_rows = []

    for index, image_path in enumerate(image_paths, 1):
        gt = gt_by_image[str(image_path)]
        result = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            conf=CONF,
            iou=NMS_IOU,
            max_det=MAX_DET,
            classes=[0],
            device=DEVICE,
            verbose=False,
            save=False,
        )[0]

        preds = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.detach().cpu().tolist()
            confs = result.boxes.conf.detach().cpu().tolist()
            for box, score in zip(xyxy, confs):
                area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                preds.append({
                    "box": box,
                    "conf": float(score),
                    "size": categorize_area(area),
                })

        # Greedy one-to-one matching, predictions considered from highest confidence.
        matched_gt = set()
        matched_pred = set()
        for pi in sorted(range(len(preds)), key=lambda j: preds[j]["conf"], reverse=True):
            best_gi = None
            best_iou = MATCH_IOU
            for gi, target in enumerate(gt):
                if gi in matched_gt:
                    continue
                overlap = box_iou(preds[pi]["box"], target["box"])
                if overlap >= best_iou:
                    best_iou = overlap
                    best_gi = gi
            if best_gi is not None:
                matched_pred.add(pi)
                matched_gt.add(best_gi)
                size = gt[best_gi]["size"]
                counts["overall"]["tp"] += 1
                counts[size]["tp"] += 1

        # Every unmatched prediction is a false positive, categorized by predicted box area.
        for pi, pred in enumerate(preds):
            if pi not in matched_pred:
                counts["overall"]["fp"] += 1
                counts[pred["size"]]["fp"] += 1

        # Every unmatched ground-truth person is a false negative, categorized by GT size.
        for gi, target in enumerate(gt):
            size = target["size"]
            counts[size]["gt"] += 1
            counts["overall"]["gt"] += 1
            if gi not in matched_gt:
                counts[size]["fn"] += 1
                counts["overall"]["fn"] += 1

        for pred in preds:
            counts["overall"]["pred"] += 1
            counts[pred["size"]]["pred"] += 1

        per_image_rows.append({
            "image": image_path.name,
            "ground_truth": len(gt),
            "predictions": len(preds),
            "matched": len(matched_gt),
            "missed": len(gt) - len(matched_gt),
            "false_positives": len(preds) - len(matched_pred),
        })

        if index % 25 == 0 or index == len(image_paths):
            print(f"  {index}/{len(image_paths)} images processed")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def metrics(row):
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            **row,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    final = {
        "overall": metrics(counts["overall"]),
        **{
            size: {
                "gt": counts[size]["gt"],
                "tp": counts[size]["tp"],
                "fn": counts[size]["fn"],
                "recall": counts[size]["tp"] / counts[size]["gt"]
                          if counts[size]["gt"] else 0.0,
                "false_positives_by_predicted_size": counts[size]["fp"],
                "predictions_by_predicted_size": counts[size]["pred"],
            }
            for size in SIZE_NAMES
        },
    }
    safe_name = model_name.lower()
    with (out_dir / f"{safe_name}_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    return final


def main():
    print("=" * 76)
    print("SMALL-OBJECT EVALUATION — CONTROLLED V2 vs V3 VALIDATION COMPARISON")
    print("=" * 76)

    if not VAL_LIST.is_file():
        raise FileNotFoundError(f"Missing validation list: {VAL_LIST}")
    for name, path in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {name}: {path}")

    image_paths = []
    for raw in VAL_LIST.read_text(encoding="utf-8-sig").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Validation image does not exist: {p}")
        image_paths.append(p)

    if not image_paths:
        raise RuntimeError("Validation list is empty.")

    print(f"Validation images: {len(image_paths)}")
    print(f"Inference: imgsz={IMGSZ}, conf={CONF}, NMS IoU={NMS_IOU}, device={DEVICE}")
    print(f"Matching: IoU >= {MATCH_IOU}")
    print("Size definitions use original-image bbox area: small <1024 px²; "
          "medium 1024–9216 px²; large >9216 px².")

    gt_by_image = {}
    gt_counts = {name: 0 for name in SIZE_NAMES}
    total_gt = 0
    for p in image_paths:
        gt = load_ground_truth(p)
        gt_by_image[str(p)] = gt
        total_gt += len(gt)
        for obj in gt:
            gt_counts[obj["size"]] += 1

    print("\nGround-truth size counts found by this script:")
    for size in SIZE_NAMES:
        print(f"  {size:6s}: {gt_counts[size]}")
    print(f"  total : {total_gt}")

    if gt_counts != EXPECTED_VAL_GT:
        print("\nWARNING: These size counts do not match the prior audit's "
              f"expected validation counts {EXPECTED_VAL_GT}.")
        print("Do NOT compare the size-stratified figures to the prior audit "
              "until the size-definition difference is resolved.")
    else:
        print("\nPASS: Ground-truth size counts match the prior verified-split audit.")

    out_dir = ROOT / "audit_outputs" / "small_object_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for model_name, checkpoint in MODELS.items():
        all_results[model_name] = evaluate_one_model(
            model_name, checkpoint, image_paths, gt_by_image, out_dir
        )

    print("\n" + "=" * 76)
    print("RESULTS — TP / FP / FN, PRECISION, RECALL, F1")
    print("=" * 76)
    for model_name, result in all_results.items():
        print(f"\n{model_name}")
        print(f"{'Group':<10}{'GT':>7}{'TP':>7}{'FN':>7}{'Recall':>11}"
              f"{'FP (pred size)':>17}")
        overall = result["overall"]
        print(f"{'overall':<10}{overall['gt']:>7}{overall['tp']:>7}{overall['fn']:>7}"
              f"{overall['recall']*100:>10.2f}%{overall['fp']:>17}")
        for group in ("small", "medium", "large"):
            r = result[group]
            print(f"{group:<10}{r['gt']:>7}{r['tp']:>7}{r['fn']:>7}"
                  f"{r['recall']*100:>10.2f}%"
                  f"{r['false_positives_by_predicted_size']:>17}")

    payload = {
        "settings": {
            "imgsz": IMGSZ, "confidence": CONF, "nms_iou": NMS_IOU,
            "matching_iou": MATCH_IOU, "device": DEVICE,
            "size_definition": {
                "small": "<1024 px^2",
                "medium": "1024..9216 px^2",
                "large": ">9216 px^2",
                "basis": "original image pixel coordinates",
            },
        },
        "validation_images": len(image_paths),
        "ground_truth_size_counts": gt_counts,
        "expected_audit_counts": EXPECTED_VAL_GT,
        "models": all_results,
    }
    json_path = out_dir / "v2_v3_small_object_comparison.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON: {json_path}")
    print(f"Saved per-image CSV files in: {out_dir}")
    print("\nIMPORTANT: This is validation-set analysis only. Do not describe it "
          "as official test-set performance.")


if __name__ == "__main__":
    main()
