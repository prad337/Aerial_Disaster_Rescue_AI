"""Full-frame YOLO inference and multi-scale sweep helpers."""

import time
import numpy as np
import pandas as pd

from src.detection.detector import predict_crop, sync_device
from src.visualisation.overlay import draw_detections


def infer_full(model, image, conf: float = 0.25, device: str = "cpu", imgsz: int = 960):
    """Run full-image YOLO inference and return (detections, elapsed_seconds, tile_count)."""
    sync_device(device)
    start = time.perf_counter()
    detections = predict_crop(model, image, conf=conf, device=device, imgsz=imgsz)
    sync_device(device)
    elapsed = time.perf_counter() - start
    return detections, elapsed, 1


def infer_at_scale(model, image, conf: float, device: str, imgsz: int):
    """Run one Ultralytics prediction pass at a specified input size."""
    return model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
        half=(str(device) == "0"),
    )[0]


def run_scale_sweep(
    model,
    image,
    conf: float,
    device: str,
    sizes: tuple[int, ...] = (640, 960, 1280),
):
    """Benchmark full-image inference across multiple input resolutions."""
    rows = []
    previews = {}

    for size in sizes:
        infer_at_scale(model, image, conf, device, size)
        sync_device(device)

        times = []
        result = None
        for _ in range(2):
            sync_device(device)
            t0 = time.perf_counter()
            result = infer_at_scale(model, image, conf, device, size)
            sync_device(device)
            times.append(time.perf_counter() - t0)

        boxes = result.boxes
        dets = []
        if boxes is not None and len(boxes):
            coords = boxes.xyxy.cpu().numpy()
            scores = boxes.conf.cpu().numpy()
            dets = [
                [float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s)]
                for b, s in zip(coords, scores)
            ]

        rows.append(
            {
                "Image size": size,
                "Detections": len(dets),
                "Mean confidence": float(np.mean([d[4] for d in dets])) if dets else np.nan,
                "Median time (s)": float(np.median(times)),
                "Run 1 (s)": times[0],
                "Run 2 (s)": times[1],
            }
        )
        previews[size] = draw_detections(image, dets, show_labels=True)

    return pd.DataFrame(rows), previews
