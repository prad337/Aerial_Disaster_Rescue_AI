import os

from pathlib import Path
from collections import defaultdict
import csv
import json

from PIL import Image
from ultralytics import YOLO


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_DIR / "dataset" / "70_percent"
    / "70_percent_test" / "images"
)

LABEL_DIR = (
    PROJECT_DIR / "dataset" / "70_percent"
    / "70_percent_test" / "labels"
)

MODEL_PATH = (
    Path(os.environ.get("AEROSAR_BASELINE_MODEL_PATH", str(Path.home() / "runs" / "detect" / "results" / "training" / "person_baseline-3" / "weights" / "best.pt")))
)

# A new folder preserves all previous experiments.
OUTPUT_DIR = PROJECT_DIR / "results" / "tiled_comparison_boundary_aware"

TILE_SIZE = 640
OVERLAP = 0.25
TILE_EDGE_MARGIN = 64

CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.45
MAX_DETECTIONS_PER_IMAGE = 300

# A ground-truth box is small if its area is <= 1% of image area.
SMALL_AREA_FRACTION = 0.01


# ==================================================
# 2. GROUND-TRUTH AND GEOMETRY HELPERS
# ==================================================

def read_ground_truth(label_path, image_width, image_height):
    """Convert YOLO-normalized labels into pixel-coordinate boxes."""

    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing label file: {label_path}"
        )

    boxes = []

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(),
        start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"Invalid label in {label_path}, line {line_number}"
            )

        class_id = int(parts[0])
        x, y, w, h = map(float, parts[1:])

        if w <= 0 or h <= 0:
            raise ValueError(
                f"Invalid box dimensions in {label_path}, "
                f"line {line_number}"
            )

        x1 = (x - w / 2) * image_width
        y1 = (y - h / 2) * image_height
        x2 = (x + w / 2) * image_width
        y2 = (y + h / 2) * image_height

        boxes.append({
            "class": class_id,
            "box": [x1, y1, x2, y2],
            "small": (
                w * h <= SMALL_AREA_FRACTION
            )
        })

    return boxes


def tile_starts(length):
    """Cover the full image, including its far edge."""

    if length <= TILE_SIZE:
        return [0]

    step = int(TILE_SIZE * (1 - OVERLAP))
    starts = list(range(0, length - TILE_SIZE + 1, step))
    final_start = length - TILE_SIZE

    if starts[-1] != final_start:
        starts.append(final_start)

    return starts


def box_iou(box_a, box_b):
    """Calculate intersection-over-union for two pixel boxes."""

    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    intersection = (
        max(0.0, ix2 - ix1) *
        max(0.0, iy2 - iy1)
    )

    area_a = (
        max(0.0, box_a[2] - box_a[0]) *
        max(0.0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0.0, box_b[2] - box_b[0]) *
        max(0.0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ==================================================
# 3. GLOBAL NON-MAXIMUM SUPPRESSION
# ==================================================

def merge_detections(detections):
    """
    Suppress duplicate detections after converting all boxes
    into full-image coordinates.
    """

    kept = []

    class_ids = sorted(set(d["class"] for d in detections))

    for class_id in class_ids:
        candidates = [
            d for d in detections
            if d["class"] == class_id
        ]

        candidates.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        while candidates:
            best = candidates.pop(0)
            kept.append(best)

            candidates = [
                candidate for candidate in candidates
                if box_iou(best["box"], candidate["box"]) < NMS_IOU
            ]

    kept.sort(key=lambda d: d["confidence"], reverse=True)

    return kept[:MAX_DETECTIONS_PER_IMAGE]


# ==================================================
# 4. NORMAL WHOLE-IMAGE INFERENCE
# ==================================================

def predict_normal(model, image):
    result = model.predict(
        source=image,
        imgsz=640,
        conf=CONFIDENCE,
        iou=NMS_IOU,
        max_det=MAX_DETECTIONS_PER_IMAGE,
        device=0,
        verbose=False
    )[0]

    detections = []

    for box in result.boxes:
        detections.append({
            "class": int(box.cls[0].item()),
            "confidence": float(box.conf[0].item()),
            "box": [float(v) for v in box.xyxy[0].tolist()]
        })

    return detections


# ==================================================
# 5. BOUNDARY-AWARE TILED INFERENCE
# ==================================================

def predict_tiled(model, image):
    """
    Run overlapping tile inference.

    Detections near internal tile boundaries are rejected because
    partial objects can produce poor boxes there. Image-border
    detections are retained because no neighbouring tile exists
    outside the image.
    """

    image_width, image_height = image.size
    detections = []

    for top in tile_starts(image_height):
        for left in tile_starts(image_width):

            right = min(left + TILE_SIZE, image_width)
            bottom = min(top + TILE_SIZE, image_height)

            tile = image.crop((left, top, right, bottom))
            tile_width, tile_height = tile.size

            result = model.predict(
                source=tile,
                imgsz=640,
                conf=CONFIDENCE,
                iou=NMS_IOU,
                max_det=MAX_DETECTIONS_PER_IMAGE,
                device=0,
                verbose=False
            )[0]

            for box in result.boxes:
                x1, y1, x2, y2 = [
                    float(v) for v in box.xyxy[0].tolist()
                ]

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                # Ignore detections close to internal vertical edges.
                # Keep detections near the real image boundaries.
                if left > 0 and center_x < TILE_EDGE_MARGIN:
                    continue

                if (
                    right < image_width
                    and center_x > tile_width - TILE_EDGE_MARGIN
                ):
                    continue

                # Ignore detections close to internal horizontal edges.
                if top > 0 and center_y < TILE_EDGE_MARGIN:
                    continue

                if (
                    bottom < image_height
                    and center_y > tile_height - TILE_EDGE_MARGIN
                ):
                    continue

                # Translate tile coordinates to full-image coordinates.
                full_box = [
                    max(0.0, min(x1 + left, image_width)),
                    max(0.0, min(y1 + top, image_height)),
                    max(0.0, min(x2 + left, image_width)),
                    max(0.0, min(y2 + top, image_height))
                ]

                if (
                    full_box[2] <= full_box[0]
                    or full_box[3] <= full_box[1]
                ):
                    continue

                detections.append({
                    "class": int(box.cls[0].item()),
                    "confidence": float(box.conf[0].item()),
                    "box": full_box
                })

    # Merge duplicates across all tiles, not separately per tile.
    return merge_detections(detections)


# ==================================================
# 6. METRICS
# ==================================================

def calculate_metrics(ground_truth, predictions):
    """One-to-one class-aware matching at IoU 0.50."""

    matched_gt = set()
    true_positives = 0
    false_positives = 0

    predictions = sorted(
        predictions,
        key=lambda d: d["confidence"],
        reverse=True
    )

    for prediction in predictions:
        best_iou = 0.0
        best_index = None

        for index, gt in enumerate(ground_truth):
            if index in matched_gt:
                continue

            if gt["class"] != prediction["class"]:
                continue

            overlap = box_iou(gt["box"], prediction["box"])

            if overlap > best_iou:
                best_iou = overlap
                best_index = index

        if best_index is not None and best_iou >= MATCH_IOU:
            matched_gt.add(best_index)
            true_positives += 1
        else:
            false_positives += 1

    small_gt_indices = {
        i for i, gt in enumerate(ground_truth)
        if gt["small"]
    }

    small_matched = len(small_gt_indices & matched_gt)

    return {
        "ground_truth": len(ground_truth),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "small_ground_truth": len(small_gt_indices),
        "small_true_positives": small_matched
    }


# ==================================================
# 7. EVALUATE THE SAME TEST IMAGES
# ==================================================

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model weights not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists() or not LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Check these folders:\n{IMAGE_DIR}\n{LABEL_DIR}"
        )

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not image_paths:
        raise RuntimeError(f"No images found in {IMAGE_DIR}")

    model = YOLO(str(MODEL_PATH))

    totals = {
        "normal": defaultdict(int),
        "tiled": defaultdict(int)
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for number, image_path in enumerate(image_paths, start=1):
        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        with Image.open(image_path) as opened:
            image = opened.convert("RGB")

        width, height = image.size
        ground_truth = read_ground_truth(
            label_path, width, height
        )

        normal_predictions = predict_normal(model, image)
        tiled_predictions = predict_tiled(model, image)

        for method, predictions in (
            ("normal", normal_predictions),
            ("tiled", tiled_predictions)
        ):
            scores = calculate_metrics(
                ground_truth, predictions
            )

            for key, value in scores.items():
                totals[method][key] += value

        if number % 25 == 0 or number == len(image_paths):
            print(f"Processed {number}/{len(image_paths)} images")

    # --------------------------------------------------
    # Summarize metrics
    # --------------------------------------------------

    summary = {}

    for method in ("normal", "tiled"):
        values = totals[method]

        gt_count = values["ground_truth"]
        small_count = values["small_ground_truth"]
        prediction_count = (
            values["true_positives"] +
            values["false_positives"]
        )

        summary[method] = {
            "images_evaluated": len(image_paths),
            "ground_truth_objects": gt_count,
            "true_positives": values["true_positives"],
            "false_positives": values["false_positives"],
            "predictions": prediction_count,
            "precision": (
                values["true_positives"] / prediction_count
                if prediction_count else 0.0
            ),
            "recall": (
                values["true_positives"] / gt_count
                if gt_count else 0.0
            ),
            "small_objects": small_count,
            "small_true_positives": values["small_true_positives"],
            "small_object_recall": (
                values["small_true_positives"] / small_count
                if small_count else 0.0
            )
        }

    normal_recall = summary["normal"]["recall"]
    tiled_recall = summary["tiled"]["recall"]
    normal_small = summary["normal"]["small_object_recall"]
    tiled_small = summary["tiled"]["small_object_recall"]

    summary["settings"] = {
        "confidence_threshold": CONFIDENCE,
        "matching_iou_threshold": MATCH_IOU,
        "nms_iou_threshold": NMS_IOU,
        "max_detections_per_image": MAX_DETECTIONS_PER_IMAGE,
        "tile_size": TILE_SIZE,
        "tile_overlap": OVERLAP,
        "tile_edge_margin_pixels": TILE_EDGE_MARGIN,
        "note": (
            "Recall/precision comparison, not mAP. Both methods use "
            "the same model, confidence threshold, test images and "
            "ground-truth labels. Tiled inference applies boundary "
            "filtering and global class-wise NMS."
        )
    }

    summary["improvement_percentage_points"] = {
        "overall_recall": (tiled_recall - normal_recall) * 100,
        "small_object_recall": (tiled_small - normal_small) * 100
    }

    json_path = OUTPUT_DIR / "comparison_summary.json"
    csv_path = OUTPUT_DIR / "comparison_summary.csv"

    json_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Method", "Images", "Ground truth",
            "True positives", "False positives", "Predictions",
            "Precision", "Recall", "Small objects",
            "Small true positives", "Small-object recall"
        ])

        for method in ("normal", "tiled"):
            row = summary[method]

            writer.writerow([
                method,
                row["images_evaluated"],
                row["ground_truth_objects"],
                row["true_positives"],
                row["false_positives"],
                row["predictions"],
                row["precision"],
                row["recall"],
                row["small_objects"],
                row["small_true_positives"],
                row["small_object_recall"]
            ])

    print("\n===== NORMAL VS TILED COMPARISON =====")

    for method in ("normal", "tiled"):
        row = summary[method]

        print(f"\n{method.upper()}")
        print(f"Recall: {row['recall']:.4f}")
        print(f"Small-object recall: {row['small_object_recall']:.4f}")
        print(f"False positives: {row['false_positives']}")
        print(f"Precision: {row['precision']:.4f}")
        print(f"Predictions: {row['predictions']}")

    print("\nIMPROVEMENT (percentage points)")
    print(
        "Overall recall: "
        f"{summary['improvement_percentage_points']['overall_recall']:.2f}"
    )
    print(
        "Small-object recall: "
        f"{summary['improvement_percentage_points']['small_object_recall']:.2f}"
    )

    print(f"\nSaved summary: {json_path}")
    print(f"Saved CSV: {csv_path}")


if __name__ == "__main__":
    main()
