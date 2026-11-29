import os
from pathlib import Path
import csv
import time

from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = Path(os.environ.get("C2A_DATASET_DIR", "./data/C2A_Dataset/new_dataset3"))

IMAGE_DIR = DATASET / "test" / "images"
LABEL_DIR = DATASET / "test" / "labels"

MODEL_PATH = (
    ROOT
    / "training"
    / "c2a_experiments"
    / "v3_c2a_finetune_960-9"
    / "weights"
    / "best.pt"
)

OUTPUT_DIR = ROOT / "training" / "c2a_experiments"

IMG_SIZE = 960
CONF_THRESHOLD = 0.25
MATCH_IOU_THRESHOLD = 0.50
NMS_IOU_THRESHOLD = 0.70

# CPU inference to avoid GPU memory errors
DEVICE = "cpu"


# ============================================================
# SIZE CATEGORIES
# ============================================================

SIZE_BINS = {
    "Tiny (<=16 px)": (0, 16),
    "Small (16-32 px)": (16, 32),
    "Medium (32-64 px)": (32, 64),
    "Large (>64 px)": (64, float("inf")),
}


def get_size_category(size):

    if size <= 16:
        return "Tiny (<=16 px)"

    elif size <= 32:
        return "Small (16-32 px)"

    elif size <= 64:
        return "Medium (32-64 px)"

    else:
        return "Large (>64 px)"


# ============================================================
# LOAD GROUND-TRUTH LABELS
# ============================================================

def load_ground_truth(label_path, image_width, image_height):

    ground_truth = []

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r") as file:

        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id, xc, yc, bw, bh = map(float, values)

            # Person class only
            if int(class_id) != 0:
                continue

            # Convert normalized coordinates to pixels

            xc *= image_width
            yc *= image_height

            bw *= image_width
            bh *= image_height

            x1 = xc - bw / 2
            y1 = yc - bh / 2

            x2 = xc + bw / 2
            y2 = yc + bh / 2

            # Normalize object size to 960-pixel scale

            scale = IMG_SIZE / max(
                image_width,
                image_height
            )

            normalized_size = max(bw, bh) * scale

            category = get_size_category(normalized_size)

            ground_truth.append({
                "box": [x1, y1, x2, y2],
                "size": normalized_size,
                "category": category,
            })

    return ground_truth


# ============================================================
# CALCULATE IoU
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = (
        intersection_width * intersection_height
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


# ============================================================
# MATCH PREDICTIONS WITH GROUND TRUTH
# ============================================================

def match_predictions(predictions, ground_truth):

    matched_gt = set()

    true_positives = 0
    false_positives = 0

    category_tp = {
        category: 0
        for category in SIZE_BINS
    }

    # Process predictions from highest confidence to lowest

    predictions = sorted(
        predictions,
        key=lambda x: x["confidence"],
        reverse=True
    )

    for prediction in predictions:

        best_iou = 0
        best_gt_index = -1

        for gt_index, gt in enumerate(ground_truth):

            if gt_index in matched_gt:
                continue

            iou = calculate_iou(
                prediction["box"],
                gt["box"]
            )

            if iou > best_iou:

                best_iou = iou
                best_gt_index = gt_index

        # Correct detection

        if (
            best_gt_index >= 0
            and best_iou >= MATCH_IOU_THRESHOLD
        ):

            matched_gt.add(best_gt_index)

            true_positives += 1

            category = ground_truth[
                best_gt_index
            ]["category"]

            category_tp[category] += 1

        else:

            false_positives += 1

    return (
        true_positives,
        false_positives,
        matched_gt,
        category_tp
    )


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("SMALL PERSON DETECTION EVALUATION")
    print("=" * 65)

    print("Model:", MODEL_PATH)
    print("Test images:", IMAGE_DIR)
    print("Confidence threshold:", CONF_THRESHOLD)
    print("Matching IoU threshold:", MATCH_IOU_THRESHOLD)
    print("Image size:", IMG_SIZE)
    print("Device:", DEVICE)
    print()

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():

        raise FileNotFoundError(
            f"Test image directory not found: {IMAGE_DIR}"
        )

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    image_paths = sorted(
        [
            path
            for path in IMAGE_DIR.iterdir()
            if path.suffix.lower() in image_extensions
        ]
    )

    total_images = len(image_paths)

    print(f"Evaluating {total_images} test images...")
    print()
    print("CPU mode: GPU memory will not be used.")
    print("Processing one image at a time.")
    print()

    model = YOLO(str(MODEL_PATH))

    # Overall statistics

    total_gt = 0
    total_tp = 0
    total_fp = 0

    # Size-based statistics

    category_gt = {
        category: 0
        for category in SIZE_BINS
    }

    category_tp = {
        category: 0
        for category in SIZE_BINS
    }

    category_missed = {
        category: 0
        for category in SIZE_BINS
    }

    # Per-image results

    per_image_results = []

    start_time = time.time()

    # ========================================================
    # IMAGE-BY-IMAGE INFERENCE
    # ========================================================

    for image_index, image_path in enumerate(
        image_paths,
        start=1
    ):

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        # CPU inference on a single image

        result = model.predict(
            source=str(image_path),
            imgsz=IMG_SIZE,
            conf=CONF_THRESHOLD,
            iou=NMS_IOU_THRESHOLD,
            device=DEVICE,
            batch=1,
            verbose=False
        )[0]

        image_height, image_width = result.orig_shape

        # Ground truth

        ground_truth = load_ground_truth(
            label_path,
            image_width,
            image_height
        )

        # Predictions

        predictions = []

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):

            boxes = result.boxes.xyxy.cpu().numpy()

            confidences = (
                result.boxes.conf.cpu().numpy()
            )

            for box, confidence in zip(
                boxes,
                confidences
            ):

                predictions.append({
                    "box": box.tolist(),
                    "confidence": float(confidence)
                })

        # Match predictions to ground truth

        (
            tp,
            fp,
            matched_gt,
            image_category_tp
        ) = match_predictions(
            predictions,
            ground_truth
        )

        # Update overall counters

        total_gt += len(ground_truth)
        total_tp += tp
        total_fp += fp

        # Per-image category counters

        image_category_gt = {
            category: 0
            for category in SIZE_BINS
        }

        image_category_missed = {
            category: 0
            for category in SIZE_BINS
        }

        for gt_index, gt in enumerate(ground_truth):

            category = gt["category"]

            image_category_gt[category] += 1
            category_gt[category] += 1

            if gt_index not in matched_gt:

                image_category_missed[category] += 1
                category_missed[category] += 1

        for category in SIZE_BINS:

            category_tp[category] += (
                image_category_tp[category]
            )

        # Per-image statistics

        per_image_results.append({

            "image": image_path.name,

            "ground_truth": len(ground_truth),

            "predictions": len(predictions),

            "true_positives": tp,

            "false_positives": fp,

            "missed": len(ground_truth) - tp,

            "tiny_gt": image_category_gt[
                "Tiny (<=16 px)"
            ],

            "tiny_tp": image_category_tp[
                "Tiny (<=16 px)"
            ],

            "small_gt": image_category_gt[
                "Small (16-32 px)"
            ],

            "small_tp": image_category_tp[
                "Small (16-32 px)"
            ],

            "medium_gt": image_category_gt[
                "Medium (32-64 px)"
            ],

            "medium_tp": image_category_tp[
                "Medium (32-64 px)"
            ],

            "large_gt": image_category_gt[
                "Large (>64 px)"
            ],

            "large_tp": image_category_tp[
                "Large (>64 px)"
            ],
        })

        # Progress display

        if (
            image_index % 50 == 0
            or image_index == total_images
        ):

            elapsed = time.time() - start_time

            print(
                f"Progress: {image_index}/{total_images} "
                f"({image_index / total_images * 100:.1f}%) "
                f"| elapsed: {elapsed / 60:.1f} min"
            )

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    elapsed = time.time() - start_time

    overall_recall = (
        total_tp / total_gt
        if total_gt > 0
        else 0
    )

    overall_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0
        else 0
    )

    print()
    print("=" * 65)
    print("OVERALL RESULTS")
    print("=" * 65)

    print(f"Images evaluated: {total_images}")
    print(f"Ground-truth persons: {total_gt}")
    print(f"Predicted persons: {total_tp + total_fp}")
    print(f"True positives: {total_tp}")
    print(f"False positives: {total_fp}")
    print(f"Missed persons: {total_gt - total_tp}")

    print(
        f"Precision: {overall_precision * 100:.2f}%"
    )

    print(
        f"Recall: {overall_recall * 100:.2f}%"
    )

    # ========================================================
    # SIZE-BASED RECALL
    # ========================================================

    print()
    print("=" * 65)
    print("PERSON DETECTION BY OBJECT SIZE")
    print("=" * 65)

    print(
        f"{'Category':<22}"
        f"{'GT':>10}"
        f"{'Detected':>12}"
        f"{'Missed':>10}"
        f"{'Recall':>12}"
    )

    print("-" * 65)

    summary_rows = []

    for category in SIZE_BINS:

        gt_count = category_gt[category]
        tp_count = category_tp[category]
        missed_count = category_missed[category]

        recall = (
            tp_count / gt_count
            if gt_count > 0
            else 0
        )

        print(
            f"{category:<22}"
            f"{gt_count:>10}"
            f"{tp_count:>12}"
            f"{missed_count:>10}"
            f"{recall * 100:>11.2f}%"
        )

        summary_rows.append({

            "category": category,

            "ground_truth": gt_count,

            "detected": tp_count,

            "missed": missed_count,

            "recall_percent": round(
                recall * 100,
                2
            )
        })

    print("-" * 65)

    print(
        f"{'OVERALL':<22}"
        f"{total_gt:>10}"
        f"{total_tp:>12}"
        f"{total_gt - total_tp:>10}"
        f"{overall_recall * 100:>11.2f}%"
    )

    print()
    print(
        f"Total evaluation time: "
        f"{elapsed / 60:.2f} minutes"
    )

    # ========================================================
    # SAVE CSV RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_csv = (
        OUTPUT_DIR
        / "small_person_recall_summary.csv"
    )

    image_csv = (
        OUTPUT_DIR
        / "small_person_recall_per_image.csv"
    )

    # Summary CSV

    with open(
        summary_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "ground_truth",
                "detected",
                "missed",
                "recall_percent"
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

        writer.writerow({

            "category": "OVERALL",

            "ground_truth": total_gt,

            "detected": total_tp,

            "missed": total_gt - total_tp,

            "recall_percent": round(
                overall_recall * 100,
                2
            )
        })

    # Per-image CSV

    with open(
        image_csv,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=per_image_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(per_image_results)

    # ========================================================
    # FINAL
    # ========================================================

    print()
    print("=" * 65)
    print("FILES SAVED")
    print("=" * 65)

    print(summary_csv)
    print(image_csv)

    print()
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()