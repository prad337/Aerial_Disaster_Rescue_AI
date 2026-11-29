
from pathlib import Path

import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from torchvision.ops import nms

# Project folder
PROJECT = Path(
    r"."
)

# Existing trained model (stored outside the project)
MODEL =  PROJECT / "training" / "disaster_rescue_v2-3" / "weights" / "best.pt"

# New test image
IMAGE = PROJECT / "Post-Disaster-Dataset-main" / "112TinyPerson" / "7PartTiny" / "05_01_0335.png"

# Save all prediction outputs inside the project
OUTPUT = PROJECT / "testing" / "pdd-tiled"

if not MODEL.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL}")

if not IMAGE.is_file():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

# Load existing trained model
model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=str(MODEL),
    confidence_threshold=0.50,
    device="cuda:0",
)

# Detect people in overlapping image slices
result = get_sliced_prediction(
    str(IMAGE),
    model,
    slice_height=256,
    slice_width=256,
    overlap_height_ratio=0.25,
    overlap_width_ratio=0.25,
    postprocess_type="GREEDYNMM",
    postprocess_match_metric="IOS",
    postprocess_match_threshold=0.5,
    verbose=1,
)

# Apply class-wise NMS to reduce duplicate boxes
predictions = result.object_prediction_list

if predictions:
    boxes = []
    scores = []
    classes = []

    for pred in predictions:
        x1, y1, x2, y2 = pred.bbox.to_xyxy()
        boxes.append([x1, y1, x2, y2])
        scores.append(float(pred.score.value))
        classes.append(int(pred.category.id))

    boxes = torch.tensor(boxes, dtype=torch.float32)
    scores = torch.tensor(scores, dtype=torch.float32)
    classes = torch.tensor(classes, dtype=torch.int64)

    kept = []

    for cls in classes.unique():
        indices = torch.where(classes == cls)[0]
        selected = nms(
            boxes[indices],
            scores[indices],
            iou_threshold=0.3,
        )
        kept.extend(indices[selected].tolist())

    result.object_prediction_list = [
        predictions[i] for i in sorted(kept)
    ]

# Save prediction inside the project folder
OUTPUT.mkdir(parents=True, exist_ok=True)

output_name = f"{IMAGE.stem}_global_nms"

result.export_visuals(
    export_dir=str(OUTPUT),
    file_name=output_name,
)

print("Test image:", IMAGE)
print("Model used:", MODEL)
print("Detections after global NMS:",
      len(result.object_prediction_list))
print("Prediction saved to:", OUTPUT / f"{output_name}.png")
