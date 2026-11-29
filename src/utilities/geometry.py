"""Shared geometry, IoU, and tile-grid calculation helpers."""

import math
import numpy as np


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a numeric value into the inclusive range [low, high]."""
    return max(low, min(high, value))


def iou_xyxy(box_a, box_b) -> float:
    """Compute Intersection-over-Union for two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def get_tile_positions(length: int, tile: int, overlap: float) -> list[int]:
    """Compute evenly spaced tile start offsets covering [0, length] without edge truncation."""
    if length <= tile * 1.25:
        return [0]

    stride = max(1, int(round(tile * (1.0 - overlap))))
    last = length - tile
    n_tiles = int(math.ceil(last / stride)) + 1
    positions = np.linspace(0, last, n_tiles).round().astype(int).tolist()
    return sorted(set(positions))
