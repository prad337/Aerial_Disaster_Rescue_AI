
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import csv
import json


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT = Path(__file__).resolve().parent

IMAGE_ROOT = PROJECT / "external_eval" / "images"
LABEL_ROOT = PROJECT / "external_eval" / "labels"

MODELS = {
    "generic_yolo11n": PROJECT / "yolo11n.pt",

    "fine_tuned_yolo11n": (
        PROJECT
        / "training"
        / "disaster_rescue_v2-4"
        / "weights"
        / "best.pt"
    )
}

# Preserve the previous experiment.
OUTPUT_ROOT = (
    PROJECT
    / "evaluation"
    / "baseline_comparison_corrected"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 640

# Low confidence threshold for collecting detections for AP50.
AP_CONFIDENCE = 0.001

# Operating threshold for precision, recall, F1 and small recall.
FIXED_CONFIDENCE = 0.25

# Ultralytics prediction NMS IoU threshold.
PREDICTION_IOU = 0.50

# Ground-truth matching IoU threshold.
MATCH_IOU = 0.50

# Project's operational small-person definition.
SMALL_OBJECT_AREA = 32 * 32

EXPECTED_IMAGES = 65
EXPECTED_GROUND_TRUTH = 947

DEVICE = 0
MAX_DETECTIONS = 1000

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


# ============================================================
# 2. DATASET LOADING AND VALIDATION
# ============================================================

def get_dataset():

    if not IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_ROOT}"
        )

    if not LABEL_ROOT.exists():
        raise FileNotFoundError(
            f"Label directory not found: {LABEL_ROOT}"
        )

    images = sorted(
        path for path in IMAGE_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if len(images) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_IMAGES} images, "
            f"but found {len(images)}."
        )

    dataset = []
    total_gt = 0

    for image_path in images:

        relative_path = image_path.relative_to(IMAGE_ROOT)

        label_path = (
            LABEL_ROOT
            / relative_path.parent
            / (image_path.stem + ".txt")
        )

        if not label_path.exists():
            raise FileNotFoundError(
                f"Missing label: {label_path}"
            )

        with Image.open(image_path) as image:
            width, height = image.size

        boxes = []

        with open(label_path, "r") as file:

            for line_number, line in enumerate(file, start=1):

                values = line.strip().split()

                if not values:
                    continue

                if len(values) != 5:
                    raise ValueError(
                        f"Invalid annotation in {label_path}, "
                        f"line {line_number}"
                    )

                cls, xc, yc, bw, bh = map(float, values)

                if int(cls) != 0:
                    continue

                if not (
                    0 <= xc <= 1
                    and 0 <= yc <= 1
                    and 0 < bw <= 1
                    and 0 < bh <= 1
                ):
                    raise ValueError(
                        f"Invalid YOLO box in {label_path}, "
                        f"line {line_number}"
                    )

                x1 = (xc - bw / 2) * width
                y1 = (yc - bh / 2) * height
                x2 = (xc + bw / 2) * width
                y2 = (yc + bh / 2) * height

                boxes.append((x1, y1, x2, y2))

        total_gt += len(boxes)

        dataset.append({
            "image": image_path,
            "relative_path": str(relative_path),
            "width": width,
            "height": height,
            "gt_boxes": boxes
        })

    if total_gt != EXPECTED_GROUND_TRUTH:
        raise RuntimeError(
            f"Expected {EXPECTED_GROUND_TRUTH} people, "
            f"but found {total_gt}. "
            "Do not compare until the dataset is verified."
        )

    print("=" * 65)
    print("DATASET VERIFICATION")
    print("=" * 65)
    print("Images:", len(dataset))
    print("Ground-truth people:", total_gt)
    print("Dataset verification successful.")

    return dataset


# ============================================================
# 3. IoU CALCULATION
# ============================================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])

    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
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


# ============================================================
# 4. ONE-TO-ONE MATCHING AT FIXED CONFIDENCE
# ============================================================

def match_image(gt_boxes, predictions):

    predictions = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True
    )

    matched_gt = set()

    for prediction in predictions:

        best_iou = 0.0
        best_gt_index = None

        for gt_index, gt_box in enumerate(gt_boxes):

            if gt_index in matched_gt:
                continue

            iou = calculate_iou(
                gt_box,
                prediction["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= MATCH_IOU
        ):
            matched_gt.add(best_gt_index)

    tp = len(matched_gt)
    fp = len(predictions) - tp
    missed = len(gt_boxes) - tp

    return tp, fp, missed, matched_gt


# ============================================================
# 5. AP50 USING ALL RETAINED CONFIDENCE SCORES
# ============================================================

def calculate_ap50(all_records):

    ranked_predictions = []
    total_gt = 0

    for image_index, record in enumerate(all_records):

        total_gt += len(record["gt_boxes"])

        for prediction in record["all_predictions"]:

            ranked_predictions.append({
                "image_index": image_index,
                "confidence": prediction["confidence"],
                "box": prediction["box"]
            })

    if total_gt == 0 or not ranked_predictions:
        return 0.0

    # Rank detections across the complete dataset.
    ranked_predictions.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    matched_per_image = [
        set() for _ in all_records
    ]

    cumulative_tp = []
    cumulative_fp = []

    tp_sum = 0
    fp_sum = 0

    for prediction in ranked_predictions:

        image_index = prediction["image_index"]

        gt_boxes = all_records[image_index]["gt_boxes"]

        best_iou = 0.0
        best_gt_index = None

        for gt_index, gt_box in enumerate(gt_boxes):

            if gt_index in matched_per_image[image_index]:
                continue

            iou = calculate_iou(
                gt_box,
                prediction["box"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = gt_index

        if (
            best_gt_index is not None
            and best_iou >= MATCH_IOU
        ):
            matched_per_image[image_index].add(best_gt_index)
            tp_sum += 1
        else:
            fp_sum += 1

        cumulative_tp.append(tp_sum)
        cumulative_fp.append(fp_sum)

    recalls = [
        value / total_gt
        for value in cumulative_tp
    ]

    precisions = [
        tp / (tp + fp)
        for tp, fp in zip(
            cumulative_tp,
            cumulative_fp
        )
    ]

    # 101-point interpolated precision-recall AP.
    interpolated_precisions = []

    for recall_level in (
        i / 100 for i in range(101)
    ):

        valid_precisions = [
            precision
            for precision, recall in zip(
                precisions,
                recalls
            )
            if recall >= recall_level
        ]

        interpolated_precisions.append(
            max(valid_precisions)
            if valid_precisions
            else 0.0
        )

    return sum(interpolated_precisions) / 101


# ============================================================
# 6. EVALUATE ONE MODEL
# ============================================================

def evaluate_model(model_name, model_path, dataset):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    print("\n" + "=" * 65)
    print("EVALUATING:", model_name)
    print("Checkpoint:", model_path)
    print("=" * 65)

    model = YOLO(str(model_path))

    all_records = []

    total_tp = 0
    total_fp = 0
    total_gt = 0

    total_small_gt = 0
    total_small_tp = 0

    image_rows = []

    for image_number, item in enumerate(dataset, start=1):

        image_path = item["image"]
        gt_boxes = item["gt_boxes"]

        # ----------------------------------------------------
        # Run inference at LOW confidence for AP50.
        # Both models receive identical settings.
        # ----------------------------------------------------

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=AP_CONFIDENCE,
            iou=PREDICTION_IOU,
            classes=[0],
            max_det=MAX_DETECTIONS,
            device=DEVICE,
            verbose=False
        )[0]

        all_predictions = []

        if result.boxes is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, score, class_id in zip(
                boxes, scores, classes
            ):

                if int(class_id) != 0:
                    continue

                x1, y1, x2, y2 = map(float, box)

                all_predictions.append({
                    "box": (x1, y1, x2, y2),
                    "confidence": float(score)
                })

        # ----------------------------------------------------
        # Fixed operating point: confidence >= 0.25
        # ----------------------------------------------------

        fixed_predictions = [
            prediction
            for prediction in all_predictions
            if prediction["confidence"] >= FIXED_CONFIDENCE
        ]

        tp, fp, missed, matched_gt = match_image(
            gt_boxes,
            fixed_predictions
        )

        # ----------------------------------------------------
        # Small-object recall
        # Area < 1024 original-image pixels squared.
        # ----------------------------------------------------

        small_gt_indices = set()

        for gt_index, box in enumerate(gt_boxes):

            box_width = box[2] - box[0]
            box_height = box[3] - box[1]

            if box_width * box_height < SMALL_OBJECT_AREA:
                small_gt_indices.add(gt_index)

        small_tp = len(
            matched_gt & small_gt_indices
        )

        # ----------------------------------------------------
        # Aggregate fixed-threshold results
        # ----------------------------------------------------

        total_tp += tp
        total_fp += fp
        total_gt += len(gt_boxes)

        total_small_gt += len(small_gt_indices)
        total_small_tp += small_tp

        # Store ALL predictions for AP50.
        all_records.append({
            "gt_boxes": gt_boxes,
            "all_predictions": all_predictions
        })

        image_rows.append({

            "model": model_name,
            "image": item["relative_path"],

            "ground_truth": len(gt_boxes),

            "all_predictions_for_AP": len(all_predictions),
            "predictions_at_0.25": len(fixed_predictions),

            "TP": tp,
            "FP": fp,
            "missed": missed,

            "small_GT": len(small_gt_indices),
            "small_TP": small_tp
        })

        print(
            f"{image_number:02d}/{len(dataset)} "
            f"{image_path.name}: "
            f"GT={len(gt_boxes)}, "
            f"Pred@0.25={len(fixed_predictions)}, "
            f"TP={tp}, FP={fp}"
        )

    # --------------------------------------------------------
    # Fixed-threshold metrics
    # --------------------------------------------------------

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

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    small_recall = (
        total_small_tp / total_small_gt
        if total_small_gt > 0
        else 0.0
    )

    # AP50 uses all detections retained at confidence 0.001.
    ap50 = calculate_ap50(all_records)

    summary = {

        "model": model_name,
        "images": len(dataset),
        "ground_truth": total_gt,

        "predictions_at_0.25": total_tp + total_fp,

        "true_positives": total_tp,
        "false_positives": total_fp,
        "missed": total_gt - total_tp,

        "precision_at_0.25": precision,
        "recall_at_0.25": recall,
        "F1_at_0.25": f1,

        "AP50_101_point": ap50,

        "small_GT": total_small_gt,
        "small_TP_at_0.25": total_small_tp,
        "small_recall_at_0.25": small_recall,

        "AP_inference_confidence": AP_CONFIDENCE,
        "fixed_metric_confidence": FIXED_CONFIDENCE,
        "prediction_NMS_IoU": PREDICTION_IOU,
        "matching_IoU": MATCH_IOU,
        "image_size": IMAGE_SIZE,
        "small_object_area_threshold": SMALL_OBJECT_AREA
    }

    # --------------------------------------------------------
    # Save individual model results
    # --------------------------------------------------------

    model_output = OUTPUT_ROOT / model_name
    model_output.mkdir(parents=True, exist_ok=True)

    csv_path = model_output / "per_image_results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=image_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(image_rows)

    summary_path = model_output / "summary.json"

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    # --------------------------------------------------------
    # Display model results
    # --------------------------------------------------------

    print("\nRESULT:", model_name)
    print("-" * 55)

    for key, value in summary.items():
        print(f"{key:<32}: {value}")

    print("\nSaved:", model_output)

    return summary, image_rows


# ============================================================
# 7. MAIN EXPERIMENT
# ============================================================

def main():

    dataset = get_dataset()

    results = []
    all_image_rows = []

    for model_name, model_path in MODELS.items():

        summary, image_rows = evaluate_model(
            model_name,
            model_path,
            dataset
        )

        results.append(summary)
        all_image_rows.extend(image_rows)

    # --------------------------------------------------------
    # Save combined comparison
    # --------------------------------------------------------

    comparison_path = (
        OUTPUT_ROOT / "model_comparison.csv"
    )

    with open(comparison_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    image_comparison_path = (
        OUTPUT_ROOT / "all_per_image_results.csv"
    )

    with open(image_comparison_path, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_image_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_image_rows)

    # --------------------------------------------------------
    # Final comparison table
    # --------------------------------------------------------

    print("\n")
    print("=" * 105)
    print("          GENERIC YOLO11n vs FINE-TUNED YOLO11n")
    print("=" * 105)

    print(
        f"{'Model':<23}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
        f"{'AP50':>10}"
        f"{'Small Rec.':>14}"
    )

    print("-" * 105)

    for result in results:

        print(
            f"{result['model']:<23}"
            f"{result['precision_at_0.25']:>12.4f}"
            f"{result['recall_at_0.25']:>10.4f}"
            f"{result['F1_at_0.25']:>10.4f}"
            f"{result['AP50_101_point']:>10.4f}"
            f"{result['small_recall_at_0.25']:>14.4f}"
        )

    print("=" * 105)

    print("\nCorrected baseline experiment completed.")
    print("Output directory:", OUTPUT_ROOT)
    print("Comparison:", comparison_path)
    print("Per-image results:", image_comparison_path)


if __name__ == "__main__":
    main()
