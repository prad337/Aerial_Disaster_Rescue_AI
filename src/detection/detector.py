"""YOLO detector loading, device synchronization, warmup, and inference."""

from pathlib import Path
from PIL import Image
from ultralytics import YOLO


def load_yolo_model(checkpoint_path: str | Path) -> YOLO:
    """Load a Ultralytics YOLO checkpoint from disk."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    return YOLO(str(path))


def sync_device(device: str) -> None:
    """Synchronize CUDA execution for accurate inference timing."""
    if str(device) == "0":
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def warmup_model(model: YOLO, device: str, imgsz: int = 960) -> None:
    """Run one dummy prediction pass to warm up the selected compute device."""
    dummy = Image.new("RGB", (imgsz, imgsz), color=(114, 114, 114))
    model.predict(
        source=dummy,
        imgsz=imgsz,
        conf=0.25,
        device=device,
        verbose=False,
        half=(str(device) == "0"),
    )
    sync_device(device)


def predict_crop(
    model: YOLO,
    crop,
    conf: float = 0.25,
    device: str = "cpu",
    imgsz: int = 960,
) -> list[list[float]]:
    """Run YOLO inference on an image or crop and return [x1, y1, x2, y2, conf] lists."""
    result = model.predict(
        source=crop,
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
        half=(str(device) == "0"),
    )[0]

    detections: list[list[float]] = []
    if result.boxes is not None and len(result.boxes):
        xyxy = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        for box, score in zip(xyxy, scores):
            detections.append(
                [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                    float(score),
                ]
            )
    return detections
