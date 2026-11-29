
from pathlib import Path
from PIL import Image
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import csv

# =====================================================
# 1. PROJECT PATHS AND EXPERIMENT SETTINGS
# =====================================================

PROJECT = Path(__file__).resolve().parent

IMAGE_ROOT = PROJECT / "external_eval" / "images"
GT_ROOT = PROJECT / "external_eval" / "labels"

MODEL_PATH = (
    PROJECT
    / "training"
    / "disaster_rescue_v2-4"
    / "weights"
    / "best.pt"
)

OUTPUT_ROOT = PROJECT / "evaluation" / "sahi_tuning"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

# Keep these settings identical to the original experiment
IOU_THRESHOLD = 0.50
SLICE_HEIGHT = 256
SLICE_WIDTH = 256
SLICE_OVERLAP = 0.25

SMALL_OBJECT_AREA = 32 * 32

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

# New experiments:
# Higher confidence filters weak detections.
# NMS suppresses overlapping duplicate detections.
CONFIGURATIONS = [
    {
        "name": "conf035_nms",
        "confidence": 0.35,
        "postprocess_type": "NMS",
        "postprocess_metric": "IOU",
        "postprocess_threshold": 0.50,
    },
    {
        "name": "conf045_nms",
        "confidence": 0.45,
        "postprocess_type": "NMS",
        "postprocess_metric": "IOU",
        "postprocess_threshold": 0.50,
    },
]


# =====================================================
# 2. READ GROUND-TRUTH YOLO LABELS
# =====================================================

def read_boxes(label_path):

    boxes = []

    if not label_path.exists():
        raise FileNotFoundError(
            f"Ground-truth label missing: {label_path}"
        )

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) < 5:
                continue

            cls, xc, yc, w, h = map(float, values[:5])

            if int(cls) != 0:
                continue

            x1 = xc - w / 2
            y1 = yc - h / 2
            x2 = xc + w / 2
            y2 = yc + h / 2

            boxes.append((x1, y1, x2, y2))

    return boxes


# =====================================================
# 3. CALCULATE IoU
# =====================================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area_a = (
        max(0, box_a[2] - box_a[0])
        * max(0, box_a[3] - box_a[1])
    )

    area_b = (
        max(0, box_b[2] - box_b[0])
        * max(0, box_b[3] - box_b[1])
    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# =====================================================
# 4. GLOBAL ONE-TO-ONE MATCHING
# =====================================================

def match_detections(gt_boxes, pred_boxes):

    if not gt_boxes or not pred_boxes:
        return set()

    ious = [
        [
            calculate_iou(gt, pred)
            for pred in pred_boxes
        ]
        for gt in gt_boxes
    ]

    matched_gt = [-1] * len(pred_boxes)

    def assign(gt_index, visited):

        candidates = sorted(
            range(len(pred_boxes)),
            key=lambda p: ious[gt_index][p],
            reverse=True
        )

        for pred_index in candidates:

            if ious[gt_index][pred_index] < IOU_THRESHOLD:
                break

            if visited[pred_index]:
                continue

            visited[pred_index] = True

            if (
                matched_gt[pred_index] == -1
                or assign(matched_gt[pred_index], visited)
            ):

                matched_gt[pred_index] = gt_index
                return True

        return False

    for gt_index in range(len(gt_boxes)):

        visited = [False] * len(pred_boxes)

        assign(gt_index, visited)

    return {
        gt_index
        for gt_index in matched_gt
        if gt_index != -1
    }


# =====================================================
# 5. DISCOVER AND VERIFY DATASET
# =====================================================

if not IMAGE_ROOT.exists():
    raise FileNotFoundError(f"Images not found: {IMAGE_ROOT}")

if not GT_ROOT.exists():
    raise FileNotFoundError(f"Labels not found: {GT_ROOT}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

images = sorted(
    path
    for path in IMAGE_ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

if len(images) != 65:
    raise RuntimeError(
        f"Expected 65 images, but found {len(images)}. "
        "Check the external evaluation dataset."
    )

for image_path in images:

    relative_path = image_path.relative_to(IMAGE_ROOT)

    gt_path = (
        GT_ROOT
        / relative_path.parent
        / (image_path.stem + ".txt")
    )

    if not gt_path.exists():
        raise FileNotFoundError(
            f"Missing ground-truth label: {gt_path}"
        )

print(f"Verified images: {len(images)}")
print("Model:", MODEL_PATH)


# =====================================================
# 6. EVALUATE ONE SAHI CONFIGURATION
# =====================================================

def evaluate_configuration(config):

    name = config["name"]
    confidence = config["confidence"]

    print("\n" + "=" * 60)
    print("STARTING CONFIGURATION:", name)
    print("Confidence:", confidence)
    print("Post-processing:", config["postprocess_type"])
    print("=" * 60)

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=str(MODEL_PATH),
        confidence_threshold=confidence,
        device="cuda:0"
    )

    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)

    total_tp = 0
    total_fp = 0
    total_gt = 0

    total_small_tp = 0
    total_small_gt = 0

    rows = []

    # -------------------------------------------------
    # Process every image
    # -------------------------------------------------

    for image_number, image_path in enumerate(images, start=1):

        relative_path = image_path.relative_to(IMAGE_ROOT)

        gt_path = (
            GT_ROOT
            / relative_path.parent
            / (image_path.stem + ".txt")
        )

        gt_boxes = read_boxes(gt_path)

        with Image.open(image_path) as image:
            image_width, image_height = image.size

        # -------------------------------------------------
        # SAHI tiled inference
        # -------------------------------------------------

        result = get_sliced_prediction(
            str(image_path),
            detection_model,

            slice_height=SLICE_HEIGHT,
            slice_width=SLICE_WIDTH,

            overlap_height_ratio=SLICE_OVERLAP,
            overlap_width_ratio=SLICE_OVERLAP,

            postprocess_type=config["postprocess_type"],
            postprocess_match_metric=config["postprocess_metric"],
            postprocess_match_threshold=config["postprocess_threshold"]
        )

        # -------------------------------------------------
        # Convert predictions to normalized image boxes
        # -------------------------------------------------

        pred_boxes = []
        prediction_lines = []

        for prediction in result.object_prediction_list:

            try:
                class_id = int(prediction.category.id)
            except (TypeError, ValueError):
                continue

            if class_id != 0:
                continue

            x1, y1, x2, y2 = prediction.bbox.to_xyxy()

            x1 = max(0, min(float(x1), image_width))
            y1 = max(0, min(float(y1), image_height))
            x2 = max(0, min(float(x2), image_width))
            y2 = max(0, min(float(y2), image_height))

            if x2 <= x1 or y2 <= y1:
                continue

            xc = ((x1 + x2) / 2) / image_width
            yc = ((y1 + y2) / 2) / image_height

            width = (x2 - x1) / image_width
            height = (y2 - y1) / image_height

            pred_boxes.append((
                xc - width / 2,
                yc - height / 2,
                xc + width / 2,
                yc + height / 2
            ))

            score = float(prediction.score.value)

            prediction_lines.append(
                f"0 {xc:.8f} {yc:.8f} "
                f"{width:.8f} {height:.8f} "
                f"{score:.6f}"
            )

        # -------------------------------------------------
        # Identify small ground-truth objects
        # -------------------------------------------------

        small_gt_indices = set()

        for index, box in enumerate(gt_boxes):

            width_pixels = (
                (box[2] - box[0]) * image_width
            )

            height_pixels = (
                (box[3] - box[1]) * image_height
            )

            if width_pixels * height_pixels < SMALL_OBJECT_AREA:
                small_gt_indices.add(index)

        # -------------------------------------------------
        # Global matching
        # -------------------------------------------------

        matched_gt_indices = match_detections(
            gt_boxes,
            pred_boxes
        )

        tp = len(matched_gt_indices)
        fp = len(pred_boxes) - tp
        missed = len(gt_boxes) - tp

        small_tp = len(
            matched_gt_indices & small_gt_indices
        )

        small_gt_count = len(small_gt_indices)

        # -------------------------------------------------
        # Accumulate metrics
        # -------------------------------------------------

        total_tp += tp
        total_fp += fp
        total_gt += len(gt_boxes)

        total_small_tp += small_tp
        total_small_gt += small_gt_count

        rows.append({

            "image": str(relative_path),
            "ground_truth": len(gt_boxes),
            "predictions": len(pred_boxes),
            "true_positives": tp,
            "false_positives": fp,
            "missed": missed,
            "small_ground_truth": small_gt_count,
            "small_true_positives": small_tp

        })

        print(
            f"{image_number:02d}/{len(images)} "
            f"{image_path.name}: "
            f"GT={len(gt_boxes)}, "
            f"Pred={len(pred_boxes)}, "
            f"TP={tp}, "
            f"Small TP={small_tp}"
        )

    # -------------------------------------------------
    # Calculate metrics
    # -------------------------------------------------

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0
        else 0.0
    )

    recall = (
        total_tp / total_gt
        if total_gt > 0
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    small_recall = (
        total_small_tp / total_small_gt
        if total_small_gt > 0
        else 0.0
    )

    # -------------------------------------------------
    # Display configuration results
    # -------------------------------------------------

    print("\nRESULTS:", name)
    print("-" * 50)

    print("Images:", len(images))
    print("Ground truth:", total_gt)
    print("Predictions:", total_tp + total_fp)

    print("True positives:", total_tp)
    print("False positives:", total_fp)
    print("Missed:", total_gt - total_tp)

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 score: {f1_score:.4f}")

    print("Small GT:", total_small_gt)
    print("Small TP:", total_small_tp)
    print(f"Small recall: {small_recall:.4f}")

    # -------------------------------------------------
    # Save per-image CSV
    # -------------------------------------------------

    csv_path = output_dir / "results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    # -------------------------------------------------
    # Save summary
    # -------------------------------------------------

    summary_path = output_dir / "summary.txt"

    with open(summary_path, "w") as file:

        file.write(f"SAHI CONFIGURATION: {name}\n")
        file.write(f"Confidence: {confidence}\n")
        file.write(
            f"Post-processing: {config['postprocess_type']}\n"
        )
        file.write(
            f"Postprocess metric: {config['postprocess_metric']}\n"
        )
        file.write(
            f"Postprocess threshold: "
            f"{config['postprocess_threshold']}\n"
        )

        file.write(f"Images: {len(images)}\n")
        file.write(f"Ground truth: {total_gt}\n")
        file.write(f"Predictions: {total_tp + total_fp}\n")

        file.write(f"TP: {total_tp}\n")
        file.write(f"FP: {total_fp}\n")
        file.write(f"Missed: {total_gt - total_tp}\n")

        file.write(f"Precision: {precision:.4f}\n")
        file.write(f"Recall: {recall:.4f}\n")
        file.write(f"F1 score: {f1_score:.4f}\n")

        file.write(f"Small GT: {total_small_gt}\n")
        file.write(f"Small TP: {total_small_tp}\n")
        file.write(f"Small recall: {small_recall:.4f}\n")

    print("Saved:", output_dir)

    return {
        "configuration": name,
        "confidence": confidence,
        "postprocessing": config["postprocess_type"],
        "images": len(images),
        "ground_truth": total_gt,
        "predictions": total_tp + total_fp,
        "TP": total_tp,
        "FP": total_fp,
        "precision": precision,
        "recall": recall,
        "F1": f1_score,
        "small_GT": total_small_gt,
        "small_TP": total_small_tp,
        "small_recall": small_recall
    }


# =====================================================
# 7. RUN BOTH EXPERIMENTS
# =====================================================

all_results = []

for config in CONFIGURATIONS:

    result = evaluate_configuration(config)

    all_results.append(result)


# =====================================================
# 8. SAVE COMBINED COMPARISON TABLE
# =====================================================

comparison_path = OUTPUT_ROOT / "sahi_tuning_comparison.csv"

with open(comparison_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)


# =====================================================
# 9. FINAL COMPARISON
# =====================================================

print("\n")
print("=" * 75)
print("              SAHI TUNING COMPARISON")
print("=" * 75)

print(
    f"{'Configuration':<18}"
    f"{'Precision':>12}"
    f"{'Recall':>12}"
    f"{'F1':>12}"
    f"{'Small Recall':>16}"
)

print("-" * 75)

for result in all_results:

    print(
        f"{result['configuration']:<18}"
        f"{result['precision']:>12.4f}"
        f"{result['recall']:>12.4f}"
        f"{result['F1']:>12.4f}"
        f"{result['small_recall']:>16.4f}"
    )

print("=" * 75)

print("\nAll SAHI tuning experiments completed.")
print("Comparison saved to:", comparison_path)
