"""Fine-tune the PDD V3 YOLO11n model on the C2A dataset at 960x960 resolution."""

import argparse
import multiprocessing
from pathlib import Path
import sys

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on the C2A aerial person dataset.")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=ROOT / "training" / "final_model" / "best.pt",
        help="Starting YOLO checkpoint (originally PDD V3 disaster_rescue_v3_finetune_960/weights/best.pt).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "configs" / "c2a_dataset.yaml",
        help="Path to dataset YAML file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "training" / "runs",
        help="Directory where training outputs are saved.",
    )
    parser.add_argument("--name", type=str, default="v3_c2a_finetune_960")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.base_model.is_file():
        raise FileNotFoundError(f"Base model not found: {args.base_model}")
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    model = YOLO(str(args.base_model))
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=8,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=0,
        optimizer="AdamW",
        lr0=0.0001,
        lrf=0.1,
        weight_decay=0.0005,
        warmup_epochs=1,
        close_mosaic=8,
        amp=(str(args.device) != "cpu"),
        deterministic=True,
        seed=42,
        save=True,
        save_period=5,
        plots=True,
        val=True,
        split="val",
        project=str(args.output_dir),
        name=args.name,
        exist_ok=False,
        verbose=True,
    )
    print("Training finished. Results saved to:", Path(results.save_dir))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
