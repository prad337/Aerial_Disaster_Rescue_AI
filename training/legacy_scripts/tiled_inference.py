import os

from pathlib import Path
import json

from ultralytics import YOLO
from torchvision.ops import nms
from PIL import Image
import torch

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    Path(os.environ.get("AEROSAR_BASELINE_MODEL_PATH", str(Path.home() / "runs" / "detect" / "results" / "training" / "person_baseline-3" / "weights" / "best.pt")))
)

IMAGE_PATH = (
    PROJECT_DIR
    / "dataset"
    / "70_percent"
    / "70_percent_test"
    / "images"
    / "307_frame00770.jpg"
)

OUTPUT_DIR = PROJECT_DIR / "results" / "tiled_inference"

# Tiling settings
TILE_SIZE = 640
OVERLAP = 0.20
CONFIDENCE = 0.25
MERGE_IOU = 0.50


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    model = YOLO(str(MODEL_PATH))
    detections = []

    # Open the image only once
    with Image.open(IMAGE_PATH) as source_image:
        image = source_image.convert("RGB")
        image_width, image_height = image.size

        step = int(TILE_SIZE * (1 - OVERLAP))

        for top in range(0, image_height, step):
            for left in range(0, image_width, step):
                right = min(left + TILE_SIZE, image_width)
                bottom = min(top + TILE_SIZE, image_height)

                if right - left < 100 or bottom - top < 100:
                    continue

                tile = image.crop((left, top, right, bottom))

                result = model.predict(
                    source=tile,
                    imgsz=640,
                    conf=CONFIDENCE,
                    device=0,
                    verbose=False
                )[0]

                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()

                    # Convert tile coordinates to full-image coordinates
                    x1 += left
                    x2 += left
                    y1 += top
                    y2 += top

                    # Clip boxes to image boundaries
                    x1 = max(0, min(x1, image_width))
                    x2 = max(0, min(x2, image_width))
                    y1 = max(0, min(y1, image_height))
                    y2 = max(0, min(y2, image_height))

                    detections.append({
                        "class": int(box.cls[0].item()),
                        "confidence": float(box.conf[0].item()),
                        "box": [x1, y1, x2, y2]
                    })

    raw_count = len(detections)

    # Merge overlapping detections class by class
    merged = []

    if detections:
        boxes = torch.tensor(
            [d["box"] for d in detections], dtype=torch.float32
        )
        scores = torch.tensor(
            [d["confidence"] for d in detections], dtype=torch.float32
        )
        classes = torch.tensor(
            [d["class"] for d in detections], dtype=torch.int64
        )

        for class_id in classes.unique():
            indices = torch.where(classes == class_id)[0]

            keep = nms(
                boxes[indices],
                scores[indices],
                MERGE_IOU
            )

            for local_index in keep.tolist():
                detection_index = indices[local_index].item()
                merged.append(detections[detection_index])

    # Sort by confidence
    merged.sort(key=lambda item: item["confidence"], reverse=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "tile_detections_merged.json"
    output_file.write_text(
        json.dumps(merged, indent=2),
        encoding="utf-8"
    )

    # Save an annotated image for visual inspection
    with Image.open(IMAGE_PATH) as source_image:
        annotated = source_image.convert("RGB")

    from PIL import ImageDraw
    draw = ImageDraw.Draw(annotated)

    for detection in merged:
        x1, y1, x2, y2 = detection["box"]
        confidence = detection["confidence"]

        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        draw.text(
            (x1, max(0, y1 - 18)),
            f"person {confidence:.2f}",
            fill="red"
        )

    image_output = OUTPUT_DIR / "tiled_result.jpg"
    annotated.save(image_output)

    print(f"Image size: {image_width} x {image_height}")
    print(f"Raw tile detections: {raw_count}")
    print(f"Detections after NMS: {len(merged)}")
    print(f"Merged detections saved to: {output_file}")
    print(f"Annotated image saved to: {image_output}")
    print("Tiled inference completed.")


if __name__ == "__main__":
    main()
