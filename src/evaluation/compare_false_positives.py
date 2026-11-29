
from pathlib import Path
from datetime import datetime
import csv
import cv2
import numpy as np
from ultralytics import YOLO

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_MODEL = (
    ROOT / "training" / "c2a_experiments" /
    "v3_c2a_finetune_960-9" / "weights" / "best.pt"
)

NEW_MODEL = (
    ROOT / "training" / "hard_negative_experiments" /
    "c2a_hard_negative_v2_20261125_014004" /
    "weights" / "best.pt"
)

VAL_IMAGES = (
    ROOT / "datasets" / "c2a_hard_negative_yolo" /
    "val" / "images"
)

VAL_LABELS = (
    ROOT / "datasets" / "c2a_hard_negative_yolo" /
    "val" / "labels"
)

IMAGE_SIZE = 960
CONFIDENCE = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70
DEVICE = 0

# ============================================================
# OUTPUT
# ============================================================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

OUTPUT = ROOT / "evaluation" / f"fp_comparison_{timestamp}"
ORIGINAL_OUTPUT = OUTPUT / "original_model"
NEW_OUTPUT = OUTPUT / "new_model"

ORIGINAL_OUTPUT.mkdir(parents=True, exist_ok=True)
NEW_OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# HELPERS
# ============================================================

def load_ground_truth(label_path, width, height):
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                continue

            cls, xc, yc, bw, bh = map(float, parts)

            if int(cls) != 0:
                continue

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            boxes.append([x1, y1, x2, y2])

    return boxes


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate_image(predictions, ground_truth):
    """
    Greedy one-to-one matching.
    Each ground-truth person can match only one prediction.
    """

    predictions = sorted(
        predictions,
        key=lambda item: item["confidence"],
        reverse=True
    )

    matched_gt = set()
    results = []

    for pred in predictions:
        best_iou = 0
        best_index = -1

        for i, gt in enumerate(ground_truth):
            if i in matched_gt:
                continue

            iou = calculate_iou(pred["box"], gt)

            if iou > best_iou:
                best_iou = iou
                best_index = i

        if best_iou >= MATCH_IOU:
            matched_gt.add(best_index)
            results.append({
                **pred,
                "status": "TP",
                "matched_iou": best_iou
            })
        else:
            results.append({
                **pred,
                "status": "FP",
                "matched_iou": best_iou
            })

    false_negatives = len(ground_truth) - len(matched_gt)

    return results, false_negatives


def draw_results(image, ground_truth, predictions, save_path):
    # Ground-truth boxes: yellow
    for box in ground_truth:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 1)

    # Predictions: green = TP, red = FP
    for pred in predictions:
        x1, y1, x2, y2 = map(int, pred["box"])

        if pred["status"] == "TP":
            color = (0, 255, 0)
        else:
            color = (0, 0, 255)

        label = f'{pred["status"]} {pred["confidence"]:.2f}'

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image, label, (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
        )

    cv2.imwrite(str(save_path), image)


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model_path, model_name, output_dir):

    print("\n" + "=" * 60)
    print(f"EVALUATING: {model_name}")
    print("=" * 60)

    model = YOLO(str(model_path))

    total_tp = 0
    total_fp = 0
    total_fn = 0

    detection_rows = []
    image_rows = []

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        p for p in VAL_IMAGES.iterdir()
        if p.suffix.lower() in image_extensions
    )

    print(f"Validation images: {len(image_paths)}")

    results_stream = model.predict(
        source=str(VAL_IMAGES),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        iou=NMS_IOU,
        device=DEVICE,
        stream=True,
        verbose=False
    )

    for count, result in enumerate(results_stream, start=1):

        image_path = Path(result.path)
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Could not read: {image_path}")
            continue

        height, width = image.shape[:2]

        label_path = VAL_LABELS / f"{image_path.stem}.txt"
        ground_truth = load_ground_truth(
            label_path, width, height
        )

        predictions = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()

            for box, confidence in zip(boxes, confidences):
                predictions.append({
                    "box": box.tolist(),
                    "confidence": float(confidence)
                })

        evaluated, fn = evaluate_image(
            predictions, ground_truth
        )

        tp = sum(p["status"] == "TP" for p in evaluated)
        fp = sum(p["status"] == "FP" for p in evaluated)

        total_tp += tp
        total_fp += fp
        total_fn += fn

        image_rows.append({
            "image": image_path.name,
            "ground_truth_people": len(ground_truth),
            "predictions": len(predictions),
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

        for pred in evaluated:
            x1, y1, x2, y2 = pred["box"]

            detection_rows.append({
                "image": image_path.name,
                "status": pred["status"],
                "confidence": round(pred["confidence"], 4),
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "matched_iou": round(pred["matched_iou"], 4)
            })

        if fp > 0:
            save_path = output_dir / image_path.name
            draw_results(
                image.copy(),
                ground_truth,
                evaluated,
                save_path
            )

        if count % 100 == 0 or count == len(image_paths):
            print(f"Processed {count}/{len(image_paths)} images")

    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0
    )

    print("\nRESULTS:", model_name)
    print("TP:", total_tp)
    print("FP:", total_fp)
    print("FN:", total_fn)
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    with open(output_dir / "detections.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image", "status", "confidence",
                "x1", "y1", "x2", "y2", "matched_iou"
            ]
        )
        writer.writeheader()
        writer.writerows(detection_rows)

    with open(output_dir / "image_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image", "ground_truth_people",
                "predictions", "TP", "FP", "FN"
            ]
        )
        writer.writeheader()
        writer.writerows(image_rows)

    return {
        "model": model_name,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "precision": precision,
        "recall": recall
    }


# ============================================================
# MAIN
# ============================================================

def main():

    required_paths = [
        ORIGINAL_MODEL,
        NEW_MODEL,
        VAL_IMAGES,
        VAL_LABELS
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing path: {path}")

    print("FALSE-POSITIVE COMPARISON")
    print("Same validation images, same confidence threshold.")
    print("Confidence:", CONFIDENCE)
    print("Matching IoU:", MATCH_IOU)

    original = evaluate_model(
        ORIGINAL_MODEL,
        "ORIGINAL_C2A",
        ORIGINAL_OUTPUT
    )

    new = evaluate_model(
        NEW_MODEL,
        "NEW_HARD_NEGATIVE",
        NEW_OUTPUT
    )

    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)

    print(f"{'Metric':<15}{'Original':>15}{'New':>15}")
    print("-" * 45)

    for metric in ["TP", "FP", "FN", "precision", "recall"]:
        print(
            f"{metric:<15}"
            f"{original[metric]:>15.4f}"
            f"{new[metric]:>15.4f}"
        )

    with open(OUTPUT / "final_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "TP", "FP", "FN", "precision", "recall"]
        )
        writer.writeheader()
        writer.writerows([original, new])

    print("\nCOMPLETE")
    print("Results saved at:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
