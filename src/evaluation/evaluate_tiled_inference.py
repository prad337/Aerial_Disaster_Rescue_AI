import os

from pathlib import Path
import time
import csv
import numpy as np
from ultralytics import YOLO
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = Path(os.environ.get("C2A_DATASET_DIR", "./data/C2A_Dataset/new_dataset3"))

IMAGE_DIR = DATASET / "val" / "images"
LABEL_DIR = DATASET / "val" / "labels"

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
GLOBAL_NMS_IOU = 0.50

TILE_SIZE =  512
TILE_OVERLAP = 0.20
TILE_STRIDE = int(TILE_SIZE * (1 - TILE_OVERLAP))

DEVICE = "0"  # GPU, one inference at a time

SIZE_LIMITS = {
    "Tiny": 16,
    "Small": 32,
    "Medium": 64,
}

# ============================================================
# HELPERS
# ============================================================

def get_size_category(box, image_width, image_height):
    """
    Categorize person using size normalized to a 960-pixel
    longest-side image scale.
    """

    x1, y1, x2, y2 = box

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)

    max_side = max(width, height)

    scale = IMG_SIZE / max(image_width, image_height)

    normalized_size = max_side * scale

    if normalized_size <= 16:
        return "Tiny"

    elif normalized_size <= 32:
        return "Small"

    elif normalized_size <= 64:
        return "Medium"

    else:
        return "Large"


def load_ground_truth(label_path, image_width, image_height):
    """
    Read YOLO labels and convert normalized coordinates
    into original image pixel coordinates.

    Class 0 = person.
    """

    ground_truth = []

    if not label_path.exists():
        return ground_truth

    with open(label_path, "r") as f:

        for line in f:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            if class_id != 0:
                continue

            xc, yc, w, h = map(float, values[1:])

            xc *= image_width
            yc *= image_height

            w *= image_width
            h *= image_height

            x1 = xc - w / 2
            y1 = yc - h / 2

            x2 = xc + w / 2
            y2 = yc + h / 2

            box = np.array(
                [x1, y1, x2, y2],
                dtype=np.float32
            )

            category = get_size_category(
                box,
                image_width,
                image_height
            )

            ground_truth.append({
                "box": box,
                "category": category
            })

    return ground_truth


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

    area1 = max(0, box1[2] - box1[0]) * max(
        0, box1[3] - box1[1]
    )

    area2 = max(0, box2[2] - box2[0]) * max(
        0, box2[3] - box2[1]
    )

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def global_nms(predictions, iou_threshold=0.50):
    """
    Remove duplicate detections generated from overlapping tiles.
    """

    if len(predictions) == 0:
        return []

    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    kept = []

    while predictions:

        best = predictions.pop(0)

        kept.append(best)

        remaining = []

        for candidate in predictions:

            iou = calculate_iou(
                best["box"],
                candidate["box"]
            )

            if iou < iou_threshold:
                remaining.append(candidate)

        predictions = remaining

    return kept


def match_predictions(
    ground_truth,
    predictions,
    iou_threshold=0.50
):
    """
    Greedy one-to-one matching.

    Each ground-truth person can match only one prediction.
    Each prediction can match only one ground-truth person.
    """

    predictions = sorted(
        predictions,
        key=lambda p: p["confidence"],
        reverse=True
    )

    matched_gt = set()

    matches = []

    for prediction in predictions:

        best_iou = 0
        best_gt_index = None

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

        if (
            best_gt_index is not None
            and best_iou >= iou_threshold
        ):

            matched_gt.add(best_gt_index)

            matches.append({
                "gt_index": best_gt_index,
                "prediction": prediction,
                "iou": best_iou
            })

    return matches


def get_tile_positions(length, tile_size, stride):

    if length <= tile_size:
        return [0]

    positions = list(
        range(0, length - tile_size + 1, stride)
    )

    final_position = length - tile_size

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


# ============================================================
# DETECTION
# ============================================================

def detect_full_image(model, image_path):

    result = model.predict(
        source=str(image_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESHOLD,
        device=DEVICE,
        verbose=False
    )[0]

    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes.xyxy.cpu().numpy()
    confidences = result.boxes.conf.cpu().numpy()

    for box, confidence in zip(boxes, confidences):

        predictions.append({
            "box": box.astype(np.float32),
            "confidence": float(confidence)
        })

    return predictions


def detect_tiled(model, image_path):

    image = np.array(Image.open(image_path).convert("RGB"))

    image_height, image_width = image.shape[:2]

    x_positions = get_tile_positions(
        image_width,
        TILE_SIZE,
        TILE_STRIDE
    )

    y_positions = get_tile_positions(
        image_height,
        TILE_SIZE,
        TILE_STRIDE
    )

    all_predictions = []

    total_tiles = len(x_positions) * len(y_positions)

    tile_number = 0

    for y in y_positions:

        for x in x_positions:

            tile_number += 1

            x2 = min(x + TILE_SIZE, image_width)
            y2 = min(y + TILE_SIZE, image_height)

            tile = image[y:y2, x:x2]

            result = model.predict(
                source=tile,
                imgsz=IMG_SIZE,
                conf=CONF_THRESHOLD,
                device=DEVICE,
                verbose=False
            )[0]

            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, confidence in zip(
                boxes,
                confidences
            ):

                # Convert tile coordinates into
                # original-image coordinates.

                global_box = box.copy()

                global_box[0] += x
                global_box[1] += y

                global_box[2] += x
                global_box[3] += y

                all_predictions.append({
                    "box": global_box.astype(np.float32),
                    "confidence": float(confidence)
                })

    # Remove duplicate detections across overlapping tiles.

    all_predictions = global_nms(
        all_predictions,
        GLOBAL_NMS_IOU
    )

    return all_predictions


# ============================================================
# EVALUATION
# ============================================================

def evaluate_image(
    image_path,
    ground_truth,
    predictions,
    image_width,
    image_height
):

    matches = match_predictions(
        ground_truth,
        predictions,
        MATCH_IOU_THRESHOLD
    )

    matched_gt_indices = {
        m["gt_index"] for m in matches
    }

    result = {
        "gt_total": len(ground_truth),
        "pred_total": len(predictions),
        "tp": len(matches),
        "fp": len(predictions) - len(matches),
        "fn": len(ground_truth) - len(matches),
    }

    for category in [
        "Tiny",
        "Small",
        "Medium",
        "Large"
    ]:

        category_gt = [
            i for i, gt in enumerate(ground_truth)
            if gt["category"] == category
        ]

        category_detected = sum(
            1 for i in category_gt
            if i in matched_gt_indices
        )

        result[f"{category}_gt"] = len(category_gt)

        result[f"{category}_tp"] = category_detected

        result[f"{category}_fn"] = (
            len(category_gt) - category_detected
        )

    return result


def create_summary(records):

    categories = [
        "Tiny",
        "Small",
        "Medium",
        "Large",
        "Overall"
    ]

    summary = []

    for mode in ["Full Image", "Tiled"]:

        mode_records = [
            r for r in records
            if r["mode"] == mode
        ]

        gt_total = sum(
            r["gt_total"] for r in mode_records
        )

        tp_total = sum(
            r["tp"] for r in mode_records
        )

        fp_total = sum(
            r["fp"] for r in mode_records
        )

        fn_total = sum(
            r["fn"] for r in mode_records
        )

        precision = (
            tp_total / (tp_total + fp_total)
            if (tp_total + fp_total) > 0
            else 0
        )

        recall = (
            tp_total / gt_total
            if gt_total > 0
            else 0
        )

        summary.append({
            "Mode": mode,
            "Category": "Overall",
            "GT": gt_total,
            "TP": tp_total,
            "FP": fp_total,
            "FN": fn_total,
            "Precision": precision,
            "Recall": recall
        })

        for category in categories[:-1]:

            gt_count = sum(
                r[f"{category}_gt"]
                for r in mode_records
            )

            tp_count = sum(
                r[f"{category}_tp"]
                for r in mode_records
            )

            fn_count = sum(
                r[f"{category}_fn"]
                for r in mode_records
            )

            category_recall = (
                tp_count / gt_count
                if gt_count > 0
                else 0
            )

            summary.append({
                "Mode": mode,
                "Category": category,
                "GT": gt_count,
                "TP": tp_count,
                "FP": "",
                "FN": fn_count,
                "Precision": "",
                "Recall": category_recall
            })

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FULL IMAGE vs TILED INFERENCE EVALUATION")
    print("=" * 65)

    print(f"Model: {MODEL_PATH}")
    print(f"Dataset: {IMAGE_DIR}")
    print(f"Device: {DEVICE}")
    print(f"Tile size: {TILE_SIZE}")
    print(f"Overlap: {TILE_OVERLAP * 100:.0f}%")
    print(f"Stride: {TILE_STRIDE}")
    print()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp"
        ]
    )

    print(f"Images found: {len(image_paths)}")
    print()

    model = YOLO(str(MODEL_PATH))

    records = []

    start_time = time.time()

    for image_index, image_path in enumerate(
        image_paths,
        start=1
    ):

        from PIL import Image

        image = Image.open(image_path)

        image_width, image_height = image.size

        label_path = (
            LABEL_DIR
            / f"{image_path.stem}.txt"
        )

        ground_truth = load_ground_truth(
            label_path,
            image_width,
            image_height
        )

        # -----------------------------
        # FULL IMAGE INFERENCE
        # -----------------------------

        full_start = time.time()

        full_predictions = detect_full_image(
            model,
            image_path
        )

        full_time = time.time() - full_start

        full_stats = evaluate_image(
            image_path,
            ground_truth,
            full_predictions,
            image_width,
            image_height
        )

        records.append({
            "image": image_path.name,
            "mode": "Full Image",
            "inference_seconds": full_time,
            **full_stats
        })

        # -----------------------------
        # TILED INFERENCE
        # -----------------------------

        tiled_start = time.time()

        tiled_predictions = detect_tiled(
            model,
            image_path
        )

        tiled_time = time.time() - tiled_start

        tiled_stats = evaluate_image(
            image_path,
            ground_truth,
            tiled_predictions,
            image_width,
            image_height
        )

        records.append({
            "image": image_path.name,
            "mode": "Tiled",
            "inference_seconds": tiled_time,
            **tiled_stats
        })

        if image_index % 25 == 0 or image_index == len(image_paths):

            elapsed = time.time() - start_time

            print(
                f"[{image_index}/{len(image_paths)}] "
                f"{image_path.name} | "
                f"Full: {full_stats['tp']}/{full_stats['gt_total']} TP | "
                f"Tiled: {tiled_stats['tp']}/{tiled_stats['gt_total']} TP | "
                f"Elapsed: {elapsed / 60:.1f} min"
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    per_image_path = (
        OUTPUT_DIR
        / "tiled_inference_768_val_per_image.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "tiled_inference_768_val_comparison.csv"
    )

    # Per-image results

    fieldnames = list(records[0].keys())

    with open(
        per_image_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    # Summary results

    summary = create_summary(records)

    with open(
        summary_path,
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Mode",
                "Category",
                "GT",
                "TP",
                "FP",
                "FN",
                "Precision",
                "Recall"
            ]
        )

        writer.writeheader()
        writer.writerows(summary)

    # ========================================================
    # DISPLAY
    # ========================================================

    print()
    print("=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    for row in summary:

        print(
            f"{row['Mode']:12} | "
            f"{row['Category']:7} | "
            f"GT: {str(row['GT']):>7} | "
            f"TP: {str(row['TP']):>7} | "
            f"FN: {str(row['FN']):>7} | "
            f"Recall: {row['Recall']:.4f}"
        )

    total_elapsed = time.time() - start_time

    print()
    print(
        f"Total evaluation time: "
        f"{total_elapsed / 60:.2f} minutes"
    )

    print()
    print("Saved:")
    print(per_image_path)
    print(summary_path)

    print()
    print("Evaluation completed successfully.")


if __name__ == "__main__":
    main()
