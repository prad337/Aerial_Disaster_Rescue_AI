"""Generate detection overlays, Gaussian density heatmap, and 5x5 priority grid."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.detector import load_yolo_model
from src.utilities.config import resolve_c2a_dataset_dir, resolve_model_path

IMG_SIZE = 960
CONF_THRESHOLD = 0.25
TILE_SIZE = 512
OVERLAP = 0.20
STRIDE = int(TILE_SIZE * (1 - OVERLAP))
NMS_IOU = 0.50
GRID_ROWS = 5
GRID_COLS = 5


def get_positions(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    positions = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def calculate_iou(box1, box2) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def apply_nms(predictions: list[dict]) -> list[dict]:
    predictions.sort(key=lambda p: p["confidence"], reverse=True)
    kept = []
    while predictions:
        best = predictions.pop(0)
        kept.append(best)
        predictions = [
            cand for cand in predictions if calculate_iou(best["box"], cand["box"]) < NMS_IOU
        ]
    return kept


def detect_tiled(model, image, device: str):
    height, width = image.shape[:2]
    xs = get_positions(width, TILE_SIZE, STRIDE)
    ys = get_positions(height, TILE_SIZE, STRIDE)
    detections = []

    for y in ys:
        for x in xs:
            x2 = min(x + TILE_SIZE, width)
            y2 = min(y + TILE_SIZE, height)
            tile = image[y:y2, x:x2]
            result = model.predict(
                source=tile,
                imgsz=IMG_SIZE,
                conf=CONF_THRESHOLD,
                device=device,
                verbose=False,
            )[0]
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for box, score in zip(boxes, scores):
                b = box.copy()
                b[0] += x
                b[1] += y
                b[2] += x
                b[3] += y
                detections.append({"box": b, "confidence": float(score)})

    return apply_nms(detections)


def create_grid_scores(detections, image_width: int, image_height: int) -> np.ndarray:
    scores = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
    for detection in detections:
        box = detection["box"]
        cx = (box[0] + box[2]) / 2
        cy = (box[1] + box[3]) / 2
        col = min(max(int(cx / image_width * GRID_COLS), 0), GRID_COLS - 1)
        row = min(max(int(cy / image_height * GRID_ROWS), 0), GRID_ROWS - 1)
        scores[row, col] += 1
    return scores


def create_heatmap(image, scores):
    height, width = image.shape[:2]
    density = cv2.resize(scores, (width, height), interpolation=cv2.INTER_CUBIC)
    density = cv2.GaussianBlur(density, (0, 0), sigmaX=width / 15, sigmaY=height / 15)
    if density.max() > 0:
        density = (density / density.max() * 255).astype(np.uint8)
    else:
        density = np.zeros_like(density, dtype=np.uint8)
    colored = cv2.applyColorMap(density, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.55, colored, 0.45, 0)


def draw_detections(image, detections):
    output = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(output)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["box"])
        draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
        draw.text((x1, max(0, y1 - 20)), f"Person {detection['confidence']:.2f}", fill="lime", font=font)
    return output


def draw_grid(image, scores):
    output = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(output)
    width, height = output.size
    cell_width = width / GRID_COLS
    cell_height = height / GRID_ROWS
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except Exception:
        font = ImageFont.load_default()

    sorted_indices = np.argsort(scores.flatten())[::-1]
    rank_map = {index: rank for rank, index in enumerate(sorted_indices, start=1)}

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x1, y1 = int(col * cell_width), int(row * cell_height)
            x2, y2 = int((col + 1) * cell_width), int((row + 1) * cell_height)
            idx = row * GRID_COLS + col
            count = int(scores[row, col])
            rank = rank_map[idx]
            draw.rectangle((x1, y1, x2, y2), outline="white", width=3)
            draw.rectangle((x1 + 5, y1 + 5, x1 + 160, y1 + 60), fill="black")
            draw.text((x1 + 10, y1 + 10), f"Zone {rank}\nPersons: {count}", fill="white", font=font)
    return output, rank_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate rescue priority heatmap and grid.")
    parser.add_argument("--image", type=Path, default=None, help="Specific input image path.")
    parser.add_argument("--model", type=Path, default=None, help="Optional YOLO checkpoint path.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "rescue_priority_heatmaps",
        help="Output folder.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Compute device.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = resolve_model_path(args.model)

    if args.image is not None:
        image_path = args.image
    else:
        c2a_test = resolve_c2a_dataset_dir() / "test" / "images"
        sample_dir = c2a_test if c2a_test.is_dir() else (ROOT / "assets" / "sample_results" / "visual_test_samples")
        images = sorted(
            p for p in sample_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        if not images:
            raise FileNotFoundError(f"No images found in {sample_dir}")
        image_path = images[0]

    model = load_yolo_model(model_path)
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    height, width = image.shape[:2]
    detections = detect_tiled(model, image, args.device)
    scores = create_grid_scores(detections, width, height)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    cv2.imwrite(str(args.output_dir / f"{stem}_heatmap.jpg"), create_heatmap(image, scores))
    draw_detections(image, detections).save(args.output_dir / f"{stem}_detections.jpg")
    grid_img, _ = draw_grid(image, scores)
    grid_img.save(args.output_dir / f"{stem}_priority_grid.jpg")

    print(f"Image: {image_path.name} ({width}x{height}) | Persons detected: {len(detections)}")
    print(f"Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
