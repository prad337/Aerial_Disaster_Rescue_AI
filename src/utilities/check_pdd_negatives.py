
from pathlib import Path
import csv
from ultralytics import YOLO

# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    ROOT / "training" / "c2a_experiments"
    / "v3_c2a_finetune_960-9" / "weights" / "best.pt"
)

NEGATIVE_DIR = (
    ROOT / "Post-Disaster-Dataset-main"
    / "test" / "81other"
)

OUTPUT_DIR = ROOT / "runs" / "pdd_81other_false_positive_check"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
CSV_PATH = OUTPUT_DIR / "results.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CONFIDENCE = 0.25
IMAGE_SIZE = 960
DEVICE = 0  # RTX 4050 GPU


# --------------------------------------------------
# CHECK PATHS
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not NEGATIVE_DIR.exists():
    raise FileNotFoundError(f"Dataset folder not found: {NEGATIVE_DIR}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SELECT VERIFIED EMPTY-LABEL CANDIDATES
# --------------------------------------------------

candidates = []
skipped_missing = 0
skipped_nonempty = 0

for image_path in sorted(NEGATIVE_DIR.iterdir()):

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        continue

    label_path = image_path.with_suffix(".txt")

    # Missing label does NOT mean negative
    if not label_path.exists():
        skipped_missing += 1
        continue

    # Non-empty label may contain real people
    if label_path.read_text(encoding="utf-8-sig").strip():
        skipped_nonempty += 1
        continue

    candidates.append(image_path)


print("\n========== PDD NEGATIVE CHECK ==========")
print(f"Empty-label candidates : {len(candidates)}")
print(f"Missing labels skipped: {skipped_missing}")
print(f"Non-empty labels skipped: {skipped_nonempty}")

if not candidates:
    print("\nNo verified empty-label candidates found.")
    print("Nothing was evaluated. No training data was changed.")
    raise SystemExit(0)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading C2A model...")
model = YOLO(str(MODEL_PATH))


# --------------------------------------------------
# RUN DETECTION
# --------------------------------------------------

results_rows = []

for index, image_path in enumerate(candidates, start=1):

    print(f"[{index}/{len(candidates)}] Checking {image_path.name}")

    results = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=CONFIDENCE,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    boxes = result.boxes
    detection_count = len(boxes) if boxes is not None else 0

    max_confidence = 0.0

    if detection_count:
        max_confidence = float(boxes.conf.max().item())

    # Save annotated image
    result.save(
        filename=str(PREDICTION_DIR / image_path.name)
    )

    results_rows.append({
        "image": image_path.name,
        "detections": detection_count,
        "max_confidence": round(max_confidence, 4),
        "possible_false_positive": detection_count > 0
    })


# --------------------------------------------------
# SAVE CSV
# --------------------------------------------------

with CSV_PATH.open("w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "image",
            "detections",
            "max_confidence",
            "possible_false_positive"
        ]
    )

    writer.writeheader()
    writer.writerows(results_rows)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

images_with_detections = sum(
    row["detections"] > 0 for row in results_rows
)

total_detections = sum(
    row["detections"] for row in results_rows
)

print("\n========== RESULTS ==========")
print(f"Images evaluated       : {len(results_rows)}")
print(f"Images with detections : {images_with_detections}")
print(f"Total detections       : {total_detections}")

print(f"\nAnnotated images: {PREDICTION_DIR}")
print(f"CSV report      : {CSV_PATH}")

print("\nCheck the annotated images manually.")
print("A detection is only a possible false positive, not confirmed ground truth.")
print("No model weights or original dataset files were modified.")
