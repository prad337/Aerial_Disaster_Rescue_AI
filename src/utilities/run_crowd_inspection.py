from pathlib import Path
from ultralytics import YOLO

model_path = Path("training/disaster_rescue_v2-4/weights/best.pt")
test_dir = Path("Post-Disaster-Dataset-main/test")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

images = [
    str(p.resolve())
    for p in test_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

print(f"Images found: {len(images)}")

if not images:
    raise FileNotFoundError(f"No images found recursively in {test_dir.resolve()}")

model = YOLO(str(model_path))

model.predict(
    source=images,
    imgsz=640,
    conf=0.10,
    iou=0.50,
    save=True,
    save_txt=True,
    save_conf=True,
    project="evaluation",
    name="crowd_inspection",
    exist_ok=True
)

print("Prediction completed.")
