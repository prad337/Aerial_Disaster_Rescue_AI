
from pathlib import Path

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT = Path(__file__).resolve().parent

MODEL = (
    PROJECT
    / "training"
    / "disaster_rescue_v2-4"
    / "weights"
    / "best.pt"
)

IMAGE_ROOT = PROJECT / "external_eval" / "images"

OUTPUT = PROJECT / "testing" / "sahi_v2"


# =====================================================
# 2. TARGET IMAGES
# =====================================================

TARGET_IMAGES = [
    "05_01_0009.png",
    "05_01_0103.png",
]


# =====================================================
# 3. CHECK PATHS
# =====================================================

if not MODEL.is_file():
    raise FileNotFoundError(
        f"Model weights not found: {MODEL}"
    )

if not IMAGE_ROOT.is_dir():
    raise FileNotFoundError(
        f"External evaluation folder not found: {IMAGE_ROOT}"
    )

OUTPUT.mkdir(parents=True, exist_ok=True)


# =====================================================
# 4. LOAD YOLO MODEL THROUGH SAHI
# =====================================================

print("Loading trained YOLO model...")

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(MODEL),
    confidence_threshold=0.25,
    device="cuda:0",
)

print("Model loaded successfully.")


# =====================================================
# 5. PROCESS EXTERNAL EVALUATION IMAGES
# =====================================================

for filename in TARGET_IMAGES:

    print("\n" + "=" * 60)
    print(f"Searching for: {filename}")

    # Search ONLY inside external_eval/images
    matches = [
        path
        for path in IMAGE_ROOT.rglob(filename)
        if path.is_file()
    ]

    if not matches:
        print(f"NOT FOUND: {filename}")
        continue

    if len(matches) > 1:
        print(f"AMBIGUOUS: Multiple copies found for {filename}")

        for path in matches:
            print(f"  {path}")

        print("Skipping this image to avoid testing the wrong copy.")
        continue

    image_path = matches[0]

    print(f"Processing: {image_path}")

    # Separate output folder for each image
    save_folder = OUTPUT / image_path.stem
    save_folder.mkdir(parents=True, exist_ok=True)

    # =================================================
    # 6. SAHI SLICED INFERENCE
    # =================================================

    result = get_sliced_prediction(
        image=str(image_path),
        detection_model=detection_model,

        slice_height=256,
        slice_width=256,

        overlap_height_ratio=0.25,
        overlap_width_ratio=0.25,

        postprocess_type="GREEDYNMM",
        postprocess_match_metric="IOS",
        postprocess_match_threshold=0.5,

        verbose=1,
    )

    # =================================================
    # 7. SAVE PREDICTION VISUALIZATION
    # =================================================

    result.export_visuals(
        export_dir=str(save_folder),
        file_name="sahi_prediction",
    )

    # =================================================
    # 8. REPORT RESULTS
    # =================================================

    detection_count = len(result.object_prediction_list)

    print(f"Detections: {detection_count}")
    print(f"Saved to: {save_folder}")


# =====================================================
# 9. COMPLETION
# =====================================================

print("\nSAHI testing completed.")
