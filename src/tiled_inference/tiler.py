"""Overlapping tiled YOLO inference, global NMS audit, and tile-size diagnostics."""

import time
import pandas as pd

from src.detection.detector import predict_crop, sync_device
from src.utilities.geometry import get_tile_positions, iou_xyxy
from src.visualisation.overlay import draw_candidate_review


def global_nms_audited(candidates: list[dict], iou_thr: float = 0.50):
    """Apply confidence-sorted greedy NMS across tile candidates and record suppression audit."""
    pending = sorted(candidates, key=lambda item: item["det"][4], reverse=True)
    kept = []
    audit = []

    while pending:
        best = pending.pop(0)
        best["nms_status"] = "kept"
        kept.append(best)

        remaining = []
        for candidate in pending:
            overlap = iou_xyxy(best["det"][:4], candidate["det"][:4])
            if overlap >= iou_thr:
                candidate["nms_status"] = "suppressed"
                candidate["suppressed_by_id"] = best["candidate_id"]
                audit.append(
                    {
                        "Suppressed candidate ID": candidate["candidate_id"],
                        "Kept candidate ID": best["candidate_id"],
                        "Suppressed confidence": candidate["det"][4],
                        "Kept confidence": best["det"][4],
                        "IoU": overlap,
                        "Suppressed box (x1,y1,x2,y2)": tuple(round(v, 2) for v in candidate["det"][:4]),
                        "Kept box (x1,y1,x2,y2)": tuple(round(v, 2) for v in best["det"][:4]),
                        "Suppressed tile": candidate["tile_id"],
                        "Kept tile": best["tile_id"],
                    }
                )
            else:
                remaining.append(candidate)
        pending = remaining

    return kept, audit


def is_suspicious_edge_strip(width: float, height: float, edge_distance: float) -> bool:
    """Flag very flat bounding boxes hugging a tile border for human review."""
    aspect = width / max(height, 1e-6)
    return bool(height <= 12.0 and aspect >= 3.5 and edge_distance <= 8.0)


def infer_tiled(
    model,
    image,
    conf: float = 0.25,
    device: str = "cpu",
    tile_size: int = 512,
    overlap: float = 0.20,
    edge_px: int = 8,
    imgsz: int = 960,
    nms_iou: float = 0.50,
):
    """Run overlapping tiled inference and merge boxes with global NMS."""
    w, h = image.size
    xs = get_tile_positions(w, tile_size, overlap)
    ys = get_tile_positions(h, tile_size, overlap)

    candidates = []
    tile_logs = []
    tile_id = 0

    sync_device(device)
    start = time.perf_counter()

    for y in ys:
        for x in xs:
            crop_right = w if len(xs) == 1 else min(x + tile_size, w)
            crop_bottom = h if len(ys) == 1 else min(y + tile_size, h)
            crop = image.crop((x, y, crop_right, crop_bottom))
            crop_dets = predict_crop(model, crop, conf=conf, device=device, imgsz=imgsz)

            tile_logs.append(
                {
                    "Tile": tile_id,
                    "Origin X": x,
                    "Origin Y": y,
                    "Crop width": crop.width,
                    "Crop height": crop.height,
                    "Candidates": len(crop_dets),
                }
            )

            for local in crop_dets:
                x1, y1, x2, y2, score = local
                edge_dist = min(x1, y1, crop.width - x2, crop.height - y2)
                candidates.append(
                    {
                        "candidate_id": len(candidates) + 1,
                        "tile_id": tile_id,
                        "tile_x": x,
                        "tile_y": y,
                        "crop_w": crop.width,
                        "crop_h": crop.height,
                        "local_box": [x1, y1, x2, y2],
                        "det": [x1 + x, y1 + y, x2 + x, y2 + y, score],
                        "edge_flag": edge_dist <= edge_px,
                        "edge_distance": edge_dist,
                        "nms_status": "pending",
                        "suppressed_by_id": None,
                    }
                )
            tile_id += 1

    before_nms = len(candidates)
    kept, nms_audit = global_nms_audited(candidates, nms_iou)

    sync_device(device)
    elapsed = time.perf_counter() - start

    candidate_rows = []
    for item in candidates:
        x1, y1, x2, y2 = item["det"][:4]
        box_w = x2 - x1
        box_h = y2 - y1
        aspect = box_w / max(box_h, 1e-6)
        suspicious_strip = is_suspicious_edge_strip(box_w, box_h, item["edge_distance"])

        candidate_rows.append(
            {
                "Candidate ID": item["candidate_id"],
                "Tile": item["tile_id"],
                "Tile origin X": item["tile_x"],
                "Tile origin Y": item["tile_y"],
                "Global x1": round(x1, 2),
                "Global y1": round(y1, 2),
                "Global x2": round(x2, 2),
                "Global y2": round(y2, 2),
                "Width": round(box_w, 2),
                "Height": round(box_h, 2),
                "Width/height ratio": round(aspect, 2),
                "Confidence": round(item["det"][4], 5),
                "Near tile edge (<= 8 px)": item["edge_flag"],
                "Distance to nearest crop edge (px)": round(item["edge_distance"], 2),
                "Review: likely edge strip": suspicious_strip,
                "NMS status": item["nms_status"],
                "Suppressed by candidate ID": item["suppressed_by_id"],
            }
        )

    audit_columns = [
        "Suppressed candidate ID",
        "Kept candidate ID",
        "Suppressed confidence",
        "Kept confidence",
        "IoU",
        "Suppressed box (x1,y1,x2,y2)",
        "Kept box (x1,y1,x2,y2)",
        "Suppressed tile",
        "Kept tile",
    ]
    diagnostics = {
        "tile_starts_x": xs,
        "tile_starts_y": ys,
        "detections_before_global_nms": before_nms,
        "detections_after_global_nms": len(kept),
        "tile_logs": tile_logs,
        "candidate_df": pd.DataFrame(candidate_rows),
        "nms_audit_df": pd.DataFrame(nms_audit, columns=audit_columns),
    }

    return [item["det"] for item in kept], elapsed, len(tile_logs), diagnostics


def run_tile_size_comparison(
    model,
    image,
    conf: float,
    device: str,
    overlap: float,
    sizes: tuple[int, ...] = (512, 640),
    imgsz: int = 960,
):
    """Compare tiled inference diagnostics across candidate tile dimensions."""
    rows = []
    previews = {}

    for size in sizes:
        _, elapsed, n_tiles, diag = infer_tiled(
            model, image, conf=conf, device=device, tile_size=size, overlap=overlap, imgsz=imgsz
        )
        candidates = diag["candidate_df"]
        suspicious = (
            int(candidates["Review: likely edge strip"].sum()) if not candidates.empty else 0
        )
        rows.append(
            {
                "Tile size": size,
                "Tiles processed": n_tiles,
                "Candidates before NMS": diag["detections_before_global_nms"],
                "Detections after NMS": diag["detections_after_global_nms"],
                "Likely edge-strip candidates (review only)": suspicious,
                "Inference time (s)": elapsed,
            }
        )
        previews[size] = draw_candidate_review(image, candidates)

    return pd.DataFrame(rows), previews
