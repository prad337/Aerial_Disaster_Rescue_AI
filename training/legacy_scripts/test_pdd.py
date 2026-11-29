
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r".")

MODEL = PROJECT / "training" / "disaster_rescue_v2-3" / "weights" / "best.pt"

IMAGE_DIR = PROJECT / "pdd_yolo" / "images" / "val"
OUTPUT_DIR = PROJECT / "testing" / "pdd-rescue-v1"

if not MODEL.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL}")

if not IMAGE_DIR.is_dir():
    raise FileNotFoundError(f"Validation images not found: {IMAGE_DIR}")

images = [
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
]

if not images:
    raise FileNotFoundError("No validation images found.")

model = YOLO(str(MODEL))

results = model.predict(
    source=str(images[0]),
    conf=0.25,
    save=True,
    project=str(OUTPUT_DIR.parent),
    name=OUTPUT_DIR.name,
    exist_ok=True
)

print("Model:", MODEL)
print("Test image:", images[0].name)
print("People detected:", len(results[0].boxes))
print("Prediction saved to:", OUTPUT_DIR)
