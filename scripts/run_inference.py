"""CLI demonstration for full-image, 512x512 tiled inference, and search-priority mapping."""

import argparse
from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.detector import load_yolo_model
from src.inference.full_inference import infer_full
from src.tiled_inference.tiler import infer_tiled
from src.utilities.config import load_model_config, resolve_model_path
from src.visualisation.overlay import draw_detections
from src.visualisation.priority_map import build_search_priority, draw_priority_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full-image and tiled YOLO person detection on an aerial image."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=ROOT
        / "assets"
        / "sample_results"
        / "visual_test_samples"
        / "collapsed_building_image0241_0.jpg",
        help="Path to input image.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to YOLO .pt checkpoint (defaults to training/final_model/best.pt).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--tile-size", type=int, default=512, help="Tile width/height in pixels.")
    parser.add_argument("--overlap", type=float, default=0.20, help="Tile overlap fraction.")
    parser.add_argument("--device", type=str, default="cpu", help="Compute device ('0' or 'cpu').")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "cli_demo",
        help="Directory to save annotated PNGs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_model_config().get("model", {})
    imgsz = int(cfg.get("imgsz", 960))
    model_path = resolve_model_path(args.model)

    if not args.image.is_file():
        raise FileNotFoundError(f"Input image not found: {args.image}")

    model = load_yolo_model(model_path)
    image = Image.open(args.image).convert("RGB")

    full_dets, full_s, _ = infer_full(
        model, image, conf=args.conf, device=args.device, imgsz=imgsz
    )
    tiled_dets, tiled_s, n_tiles, diag = infer_tiled(
        model,
        image,
        conf=args.conf,
        device=args.device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        imgsz=imgsz,
    )

    priority_df = build_search_priority(tiled_dets, image.width, image.height)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.image.stem
    draw_detections(image, full_dets, True).save(args.output_dir / f"{stem}_full.png")
    draw_detections(image, tiled_dets, True).save(args.output_dir / f"{stem}_tiled.png")
    draw_priority_grid(image, priority_df, show_boxes=True, dets=tiled_dets).save(
        args.output_dir / f"{stem}_priority_grid.png"
    )

    print(f"Model:      {model_path}")
    print(f"Image:      {args.image} ({image.width}x{image.height})")
    print(f"Full-image: {len(full_dets)} detections in {full_s:.3f}s")
    print(
        f"Tiled:      {len(tiled_dets)} detections ({n_tiles} tiles, "
        f"{diag['detections_before_global_nms']} before NMS) in {tiled_s:.3f}s"
    )
    if not priority_df.empty:
        top = priority_df.iloc[0]
        print(
            f"Top zone:   {top['Grid cell']} | Score {top['Search priority score (0-100)']:.1f}/100 "
            f"({top['Priority band']}, {int(top['Detected persons'])} detections)"
        )
    print(f"Saved outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
