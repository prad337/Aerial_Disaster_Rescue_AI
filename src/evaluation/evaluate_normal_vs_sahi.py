from pathlib import Path
import csv
import gc
import sys
import traceback

import torch
from PIL import Image
from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

PROJECT = Path(__file__).resolve().parent
TEST_ROOT = PROJECT / "Post-Disaster-Dataset-main" / "test"
MODEL_PATH = PROJECT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt"
OUTPUT_ROOT = PROJECT / "evaluation" / "normal_vs_sahi_final"

# Fixed experiment settings
NORMAL_IMAGE_SIZE = 1280
NORMAL_CONFIDENCE = 0.25
NORMAL_NMS_IOU = 0.50

SAHI_SLICE_HEIGHT = 256
SAHI_SLICE_WIDTH = 256
SAHI_OVERLAP = 0.25
SAHI_TILE_IMAGE_SIZE = 640
SAHI_CONFIDENCE = 0.25
SAHI_POSTPROCESS_IOU = 0.50

MATCH_IOU = 0.50
SMALL_OBJECT_MAX_AREA = 32 * 32
DEVICE = "0" if torch.cuda.is_available() else "cpu"
SAHI_DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
EXPECTED_IMAGES = 65
EXPECTED_GT_BOXES = 947
SAVE_VISUALS = True


def read_gt(path):
    boxes = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) < 5:
                raise ValueError(f"Malformed label: {path}:{line_number}")
            cls = int(float(parts[0]))
            if cls != 0:
                continue
            xc, yc, w, h = map(float, parts[1:5])
            if w > 0 and h > 0:
                boxes.append((cls, xc, yc, w, h))
    return boxes


def discover_dataset():
    if not TEST_ROOT.is_dir():
        raise FileNotFoundError(TEST_ROOT)

    images = sorted(
        p for p in TEST_ROOT.rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and p.with_suffix(".txt").is_file()
    )
    if not images:
        raise RuntimeError("No image/label pairs found in test category folders.")

    labels = {p: read_gt(p.with_suffix(".txt")) for p in images}
    total_gt = sum(len(v) for v in labels.values())

    if EXPECTED_IMAGES is not None and len(images) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} annotated images; found {len(images)}."
        )
    if EXPECTED_GT_BOXES is not None and total_gt != EXPECTED_GT_BOXES:
        raise RuntimeError(
            f"Expected {EXPECTED_GT_BOXES} person labels; found {total_gt}."
        )
    return images, labels, total_gt


def xywh_to_xyxy(box):
    # Ground-truth rows have 5 fields; prediction rows also include confidence.
    # Read only the first five fields so both formats are supported.
    _, xc, yc, w, h = box[:5]
    return xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2


def iou(a, b):
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_predictions(gt_boxes, predictions):
    # Greedy confidence-ordered, one-to-one matching for both methods.
    matched = set()
    tp = fp = 0
    for pred in sorted(predictions, key=lambda x: x[5], reverse=True):
        best_score, best_index = 0.0, -1
        for j, gt in enumerate(gt_boxes):
            if j in matched or pred[0] != gt[0]:
                continue
            score = iou(gt, pred)
            if score > best_score:
                best_score, best_index = score, j
        if best_index >= 0 and best_score >= MATCH_IOU:
            matched.add(best_index)
            tp += 1
        else:
            fp += 1
    return tp, fp, len(gt_boxes) - tp, matched


def small_indices(gt_boxes, width, height):
    return {
        i for i, box in enumerate(gt_boxes)
        if (box[3] * width) * (box[4] * height) < SMALL_OBJECT_MAX_AREA
    }


def run_normal(images):
    print("\n=== NORMAL YOLO ===")
    print(
        f"imgsz={NORMAL_IMAGE_SIZE}, conf={NORMAL_CONFIDENCE}, "
        f"NMS IoU={NORMAL_NMS_IOU}, device={DEVICE}"
    )
    model = YOLO(str(MODEL_PATH))
    predictions_by_image = {}
    visual_dir = OUTPUT_ROOT / "visuals" / "normal"
    if SAVE_VISUALS:
        visual_dir.mkdir(parents=True, exist_ok=True)

    for i, image_path in enumerate(images, 1):
        result = model.predict(
            source=str(image_path),
            imgsz=NORMAL_IMAGE_SIZE,
            conf=NORMAL_CONFIDENCE,
            iou=NORMAL_NMS_IOU,
            device=DEVICE,
            save=False,
            verbose=False,
        )[0]

        predictions = []
        if result.boxes is not None and len(result.boxes):
            xywhn = result.boxes.xywhn.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for box, cls, score in zip(xywhn, classes, scores):
                if int(cls) == 0:
                    predictions.append((
                        0, float(box[0]), float(box[1]),
                        float(box[2]), float(box[3]), float(score)
                    ))

        predictions_by_image[image_path] = predictions
        if SAVE_VISUALS:
            result.save(filename=str(visual_dir / f"{image_path.stem}_normal.jpg"))
        print(f"Normal {i:02d}/{len(images)} {image_path.name}: {len(predictions)}")

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions_by_image


def run_sahi(images):
    print("\n=== SAHI / TILED YOLO ===")
    print(
        f"slice={SAHI_SLICE_WIDTH}x{SAHI_SLICE_HEIGHT}, overlap={SAHI_OVERLAP}, "
        f"tile imgsz={SAHI_TILE_IMAGE_SIZE}, conf={SAHI_CONFIDENCE}, "
        f"SAHI NMS IoU={SAHI_POSTPROCESS_IOU}, device={SAHI_DEVICE}"
    )
    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(MODEL_PATH),
        confidence_threshold=SAHI_CONFIDENCE,
        image_size=SAHI_TILE_IMAGE_SIZE,
        device=SAHI_DEVICE,
    )

    predictions_by_image = {}
    visual_dir = OUTPUT_ROOT / "visuals" / "sahi"
    if SAVE_VISUALS:
        visual_dir.mkdir(parents=True, exist_ok=True)

    for i, image_path in enumerate(images, 1):
        result = get_sliced_prediction(
            image=str(image_path),
            detection_model=model,
            slice_height=SAHI_SLICE_HEIGHT,
            slice_width=SAHI_SLICE_WIDTH,
            overlap_height_ratio=SAHI_OVERLAP,
            overlap_width_ratio=SAHI_OVERLAP,
            postprocess_type="NMS",
            postprocess_match_metric="IOU",
            postprocess_match_threshold=SAHI_POSTPROCESS_IOU,
            verbose=0,
        )

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        predictions = []
        for obj in result.object_prediction_list:
            try:
                cls = int(obj.category.id)
            except (TypeError, ValueError):
                continue
            if cls != 0:
                continue

            x1, y1, x2, y2 = obj.bbox.to_xyxy()
            x1 = max(0.0, min(float(x1), image_width))
            y1 = max(0.0, min(float(y1), image_height))
            x2 = max(0.0, min(float(x2), image_width))
            y2 = max(0.0, min(float(y2), image_height))
            if x2 <= x1 or y2 <= y1:
                continue

            xc = ((x1 + x2) / 2) / image_width
            yc = ((y1 + y2) / 2) / image_height
            w = (x2 - x1) / image_width
            h = (y2 - y1) / image_height
            predictions.append((
                0, xc, yc, w, h, float(obj.score.value)
            ))

        predictions_by_image[image_path] = predictions
        if SAVE_VISUALS:
            result.export_visuals(
                export_dir=str(visual_dir),
                file_name=f"{image_path.stem}_sahi",
            )
        print(f"SAHI {i:02d}/{len(images)} {image_path.name}: {len(predictions)}")

    return predictions_by_image


def evaluate(method, images, labels, predictions_by_image):
    rows = []
    tp_total = fp_total = fn_total = 0
    small_gt_total = small_tp_total = 0

    for image_path in images:
        gt = labels[image_path]
        predictions = predictions_by_image.get(image_path, [])
        with Image.open(image_path) as image:
            width, height = image.size

        tp, fp, fn, matched = match_predictions(gt, predictions)
        small_gt = small_indices(gt, width, height)
        small_tp = len(matched & small_gt)

        tp_total += tp
        fp_total += fp
        fn_total += fn
        small_gt_total += len(small_gt)
        small_tp_total += small_tp

        rows.append({
            "method": method,
            "image": str(image_path.relative_to(PROJECT)),
            "ground_truth": len(gt),
            "predictions": len(predictions),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "small_ground_truth": len(small_gt),
            "small_TP": small_tp,
        })

    precision = tp_total / (tp_total + fp_total) if tp_total + fp_total else 0.0
    recall = tp_total / (tp_total + fn_total) if tp_total + fn_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    small_recall = small_tp_total / small_gt_total if small_gt_total else 0.0

    summary = {
        "method": method,
        "images": len(images),
        "ground_truth": sum(len(labels[p]) for p in images),
        "predictions": tp_total + fp_total,
        "TP": tp_total,
        "FP": fp_total,
        "FN": fn_total,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "small_ground_truth": small_gt_total,
        "small_TP": small_tp_total,
        "small_recall": small_recall,
    }
    return summary, rows


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {MODEL_PATH}")

    print("Checkpoint:", MODEL_PATH)
    print("Test directory:", TEST_ROOT)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    images, labels, total_gt = discover_dataset()
    print(f"\nVerified annotated images: {len(images)}")
    print(f"Verified ground-truth person boxes: {total_gt}")
    print("Images and YOLO labels are paired by same-folder filename.")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    normal_preds = run_normal(images)
    normal_summary, normal_rows = evaluate(
        "Normal YOLO 1280 / conf 0.25 / NMS 0.50",
        images, labels, normal_preds
    )
    del normal_preds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sahi_preds = run_sahi(images)
    sahi_summary, sahi_rows = evaluate(
        "SAHI 256 slices / 25% overlap / tile 640 / conf 0.25 / NMS 0.50",
        images, labels, sahi_preds
    )

    summaries = [normal_summary, sahi_summary]
    save_csv(OUTPUT_ROOT / "comparison_summary.csv", summaries)
    save_csv(
        OUTPUT_ROOT / "per_image_comparison.csv",
        normal_rows + sahi_rows
    )

    report = [
        "NORMAL YOLO VS SAHI — CONTROLLED EVALUATION",
        "=" * 62,
        f"Annotated images: {len(images)}",
        f"Ground-truth person boxes: {total_gt}",
        f"Detection matching IoU: {MATCH_IOU}",
        "",
    ]
    for s in summaries:
        report.extend([
            s["method"],
            f"TP={s['TP']} FP={s['FP']} FN={s['FN']}",
            f"Precision={s['precision']:.4f}",
            f"Recall={s['recall']:.4f}",
            f"F1={s['F1']:.4f}",
            f"Small-object recall={s['small_recall']:.4f} "
            f"({s['small_TP']}/{s['small_ground_truth']})",
            "",
        ])
    report.extend([
        "Notes:",
        "- Same checkpoint and same 65 annotated images.",
        "- Normal YOLO uses imgsz 1280.",
        "- SAHI uses 256x256 slices, 25% overlap, tile imgsz 640.",
        "- Both use confidence 0.25 and nominal NMS/postprocess IoU 0.50.",
        "- This test set was used for threshold selection; this is not an",
        "  untouched final benchmark.",
    ])
    report_path = OUTPUT_ROOT / "comparison_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n========== FINAL COMPARISON ==========")
    for s in summaries:
        print(f"\n{s['method']}")
        print(f"TP={s['TP']} FP={s['FP']} FN={s['FN']}")
        print(
            f"Precision={s['precision']:.4f} "
            f"Recall={s['recall']:.4f} F1={s['F1']:.4f}"
        )
        print(
            f"Small recall={s['small_recall']:.4f} "
            f"({s['small_TP']}/{s['small_ground_truth']})"
        )

    print("\nSaved outputs:")
    print(OUTPUT_ROOT / "comparison_summary.csv")
    print(OUTPUT_ROOT / "per_image_comparison.csv")
    print(report_path)
    if SAVE_VISUALS:
        print(OUTPUT_ROOT / "visuals")
    print("\nEVALUATION COMPLETED.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nEVALUATION FAILED:")
        traceback.print_exc()
        sys.exit(1)
