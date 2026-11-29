import os

from pathlib import Path
from ultralytics import YOLO

# Project folders
PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_YAML = PROJECT_DIR / "dataset" / "70_percent" / "data.yaml"

# Best weights from your completed training
MODEL_PATH = (
    Path(os.environ.get("AEROSAR_BASELINE_MODEL_PATH", str(Path.home() / "runs" / "detect" / "results" / "training" / "person_baseline-3" / "weights" / "best.pt")))
)

# Load trained model
model = YOLO(str(MODEL_PATH))

# Evaluate on the test split
metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    project=str(PROJECT_DIR / "results"),
    name="test_evaluation",
    exist_ok=True
)

print("\nTEST EVALUATION COMPLETE")
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"Results saved inside: {PROJECT_DIR / 'results' / 'test_evaluation'}")
