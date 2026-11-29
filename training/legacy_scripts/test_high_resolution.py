
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]

MODEL = ROOT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt"
TEST = ROOT / "Post-Disaster-Dataset-main" / "test"

TARGETS = {
    "05_01_0251.jpg",
    "05_01_0949.jpg",
    "05_01_1180.jpg",
    "05_01_1077.jpg",
    "05_01_0502.jpg",
    "05_01_0204.jpg",
}

images = [
    str(p.resolve())
    for p in TEST.rglob("*")
    if p.is_file() and p.name in TARGETS
]

found = {Path(p).name for p in images}
print("Found images:", sorted(found))
print("Missing images:", sorted(TARGETS - found))

if not images:
    raise FileNotFoundError("None of the target images were found.")

model = YOLO(str(MODEL))

model.predict(
    source=images,
    imgsz=1280,
    conf=0.10,
    iou=0.50,
    save=True,
    save_txt=True,
    save_conf=True,
    project=str(ROOT / "evaluation"),
    name="highres_1280",
    exist_ok=True,
    device=0
)

print("High-resolution experiment complete.")
