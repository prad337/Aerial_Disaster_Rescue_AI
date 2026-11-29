import os
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[2]

# Same C2A dataset used for fine-tuned model evaluation
DATA_YAML = PROJECT_DIR / "c2a_dataset.yaml"

# Original baseline checkpoint
MODEL_PATH = (
    Path(os.environ.get("AEROSAR_BASELINE_MODEL_PATH", str(Path.home() / "runs" / "detect" / "results" / "training" / "person_baseline-3" / "weights" / "best.pt")))
)

RESULTS_DIR = PROJECT_DIR / "results"

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML missing: {DATA_YAML}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Baseline model missing: {MODEL_PATH}")

print("\nLoading baseline YOLO11n model...")
print(f"Model: {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=960,
    batch=4,
    device=0,
    workers=0,
    project=str(RESULTS_DIR),
    name="baseline_on_c2a_test_960",
    exist_ok=False
)

print("\n=========================================")
print("BASELINE MODEL — C2A TEST RESULTS")
print("=========================================")
print(f"Precision:       {metrics.box.mp:.4f}")
print(f"Recall:          {metrics.box.mr:.4f}")
print(f"mAP@0.5:         {metrics.box.map50:.4f}")
print(f"mAP@0.5:0.95:    {metrics.box.map:.4f}")

print("\nResults saved at:")
print(RESULTS_DIR / "baseline_on_c2a_test_960")
print("=========================================")