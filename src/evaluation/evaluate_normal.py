
from pathlib import Path
from PIL import Image
import csv

# =====================================================
# 1. PROJECT PATHS AND SETTINGS
# =====================================================

PROJECT = Path(__file__).resolve().parent

IMAGE_ROOT = PROJECT / "external_eval" / "images"
GT_ROOT = PROJECT / "external_eval" / "labels"

PRED_ROOT = (
    Path.home()
    / "runs"
    / "detect"
    / "testing"
    / "normal_inference_65"
)

OUTPUT_DIR = PROJECT / "evaluation" / "normal_metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IOU_THRESHOLD = 0.50

# Small object: original-image bounding-box area < 32 x 32 pixels
SMALL_OBJECT_AREA = 32 * 32

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


# =====================================================
# 2. READ YOLO LABELS
# Format: class x_center y_center width height
# =====================================================

def read_boxes(label_path):

    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) < 5:
                continue

            cls, xc, yc, w, h = map(float, values[:5])

            # Person class only
            if int(cls) != 0:
                continue

            x1 = xc - w / 2
            y1 = yc - h / 2
            x2 = xc + w / 2
            y2 = yc + h / 2

            boxes.append((x1, y1, x2, y2))

    return boxes


# =====================================================
# 3. CALCULATE INTERSECTION OVER UNION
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
# Returns indices of matched ground-truth boxes.
# Each prediction and GT can be matched only once.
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

    # For every prediction, store its matched GT index.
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

    # Attempt to match every GT box.
    for gt_index in range(len(gt_boxes)):

        visited = [False] * len(pred_boxes)

        assign(gt_index, visited)

    # Return unique matched GT indices.
    return {
        gt_index
        for gt_index in matched_gt
        if gt_index != -1
    }


# =====================================================
# 5. VERIFY DATASET PATHS
# =====================================================

if not IMAGE_ROOT.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_ROOT}"
    )

if not GT_ROOT.exists():
    raise FileNotFoundError(
        f"Ground-truth folder not found: {GT_ROOT}"
    )

if not PRED_ROOT.exists():
    raise FileNotFoundError(
        f"Prediction folder not found: {PRED_ROOT}"
    )

images = sorted(
    path
    for path in IMAGE_ROOT.rglob("*")
    if path.is_file()
    and path.suffix.lower() in IMAGE_EXTENSIONS
)

if not images:
    raise RuntimeError("No evaluation images found.")

print(f"Found {len(images)} evaluation images.")


# =====================================================
# 6. INITIALIZE METRIC COUNTERS
# =====================================================

total_tp = 0
total_fp = 0
total_gt = 0

total_small_tp = 0
total_small_gt = 0

image_count = 0

rows = []


# =====================================================
# 7. EVALUATE EACH IMAGE
# =====================================================

for image_path in images:

    relative_path = image_path.relative_to(IMAGE_ROOT)

    category = relative_path.parent

    # Ground-truth label path
    gt_path = (
        GT_ROOT
        / relative_path.parent
        / (image_path.stem + ".txt")
    )

    # Prediction label path
    pred_path = (
        PRED_ROOT
        / category
        / "labels"
        / (image_path.stem + ".txt")
    )

    # Every evaluation image must have a GT label file.
    if not gt_path.exists():
        raise FileNotFoundError(
            f"Missing ground-truth label: {gt_path}"
        )

    gt_boxes = read_boxes(gt_path)

    # Missing prediction file means zero detections.
    pred_boxes = read_boxes(pred_path)

    # Original image dimensions
    with Image.open(image_path) as image:
        image_width, image_height = image.size

    # -------------------------------------------------
    # Identify small GT objects using original pixels
    # -------------------------------------------------

    small_gt_indices = set()

    for index, box in enumerate(gt_boxes):

        width_pixels = (
            (box[2] - box[0]) * image_width
        )

        height_pixels = (
            (box[3] - box[1]) * image_height
        )

        area = width_pixels * height_pixels

        if area < SMALL_OBJECT_AREA:
            small_gt_indices.add(index)

    # -------------------------------------------------
    # Perform ONE global matching operation
    # -------------------------------------------------

    matched_gt_indices = match_detections(
        gt_boxes,
        pred_boxes
    )

    # Overall true positives
    tp = len(matched_gt_indices)

    # False positives
    fp = len(pred_boxes) - tp

    # Missed ground-truth people
    missed = len(gt_boxes) - tp

    # -------------------------------------------------
    # Small-object TP from the SAME global matching
    # -------------------------------------------------

    small_tp_count = len(
        matched_gt_indices & small_gt_indices
    )

    small_gt_count = len(small_gt_indices)

    # -------------------------------------------------
    # Accumulate overall metrics
    # -------------------------------------------------

    total_tp += tp
    total_fp += fp
    total_gt += len(gt_boxes)

    total_small_tp += small_tp_count
    total_small_gt += small_gt_count

    image_count += 1

    # -------------------------------------------------
    # Save per-image results
    # -------------------------------------------------

    rows.append({

        "image": str(relative_path),

        "ground_truth": len(gt_boxes),

        "predictions": len(pred_boxes),

        "true_positives": tp,

        "false_positives": fp,

        "missed": missed,

        "small_ground_truth": small_gt_count,

        "small_true_positives": small_tp_count

    })

    print(
        f"{image_count:02d}/{len(images)} "
        f"{relative_path.name}: "
        f"GT={len(gt_boxes)}, "
        f"Pred={len(pred_boxes)}, "
        f"TP={tp}, "
        f"Small TP={small_tp_count}"
    )


# =====================================================
# 8. CALCULATE FINAL METRICS
# =====================================================

precision = (
    total_tp / (total_tp + total_fp)
    if (total_tp + total_fp) > 0
    else 0.0
)

recall = (
    total_tp / total_gt
    if total_gt > 0
    else 0.0
)

f1_score = (
    2 * precision * recall / (precision + recall)
    if (precision + recall) > 0
    else 0.0
)

small_recall = (
    total_small_tp / total_small_gt
    if total_small_gt > 0
    else 0.0
)


# =====================================================
# 9. DISPLAY FINAL RESULTS
# =====================================================

print("\n")
print("=" * 55)
print("             NORMAL INFERENCE RESULTS")
print("=" * 55)

print(f"Images evaluated       : {image_count}")
print(f"Ground-truth persons   : {total_gt}")
print(f"Total predictions      : {total_tp + total_fp}")

print("-" * 55)

print(f"True positives         : {total_tp}")
print(f"False positives        : {total_fp}")
print(f"Missed persons         : {total_gt - total_tp}")

print("-" * 55)

print(f"Precision              : {precision:.4f}")
print(f"Recall                 : {recall:.4f}")
print(f"F1 Score               : {f1_score:.4f}")

print("-" * 55)

print(f"Small GT objects       : {total_small_gt}")
print(f"Small true positives   : {total_small_tp}")
print(f"Small-object recall    : {small_recall:.4f}")

print("=" * 55)


# =====================================================
# 10. SAVE PER-IMAGE RESULTS TO CSV
# =====================================================

csv_path = (
    OUTPUT_DIR / "normal_inference_results.csv"
)

with open(csv_path, "w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


# =====================================================
# 11. SAVE SUMMARY REPORT
# =====================================================

summary_path = (
    OUTPUT_DIR / "normal_inference_summary.txt"
)

with open(summary_path, "w") as file:

    file.write("NORMAL INFERENCE EVALUATION\n")
    file.write("=" * 40 + "\n")

    file.write(f"Images evaluated: {image_count}\n")
    file.write(f"Ground truth: {total_gt}\n")
    file.write(f"Predictions: {total_tp + total_fp}\n")

    file.write(f"True positives: {total_tp}\n")
    file.write(f"False positives: {total_fp}\n")
    file.write(f"Missed persons: {total_gt - total_tp}\n")

    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1_score:.4f}\n")

    file.write(f"Small GT objects: {total_small_gt}\n")
    file.write(f"Small true positives: {total_small_tp}\n")
    file.write(f"Small-object recall: {small_recall:.4f}\n")


# =====================================================
# 12. COMPLETION
# =====================================================

print("\nEvaluation completed successfully.")

print(f"CSV saved to: {csv_path}")
print(f"Summary saved to: {summary_path}")
