
from pathlib import Path
from datetime import datetime
from multiprocessing import freeze_support
import json

import torch
from ultralytics import YOLO


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BASE_MODEL = (
    ROOT / "training" / "c2a_experiments"
    / "v3_c2a_finetune_960-9"
    / "weights" / "best.pt"
)

DATA_YAML = (
    ROOT / "datasets" / "c2a_hard_negative_yolo"
    / "c2a_hard_negative.yaml"
)

TRAIN_PROJECT = ROOT / "training" / "hard_negative_experiments"
EVAL_PROJECT = ROOT / "evaluation" / "c2a_hard_negative_v2"


# ============================================================
# TRAINING SETTINGS
# ============================================================

EPOCHS = 5
IMAGE_SIZE = 960
BATCH_SIZE = 2
VAL_BATCH = 2

LEARNING_RATE = 0.00001

DEVICE = 0
WORKERS = 0

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
EXPERIMENT_NAME = f"c2a_hard_negative_v2_{RUN_ID}"


# ============================================================
# CHECK FILES AND GPU
# ============================================================

def check_environment():

    if not BASE_MODEL.is_file():
        raise FileNotFoundError(BASE_MODEL)

    if not DATA_YAML.is_file():
        raise FileNotFoundError(DATA_YAML)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    print("\n========== ENVIRONMENT ==========")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Original model:", BASE_MODEL)
    print("Training dataset:", DATA_YAML)
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Workers:", WORKERS)


# ============================================================
# EXTRACT METRICS
# ============================================================

def extract_metrics(results):

    box = results.box

    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map)
    }


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(model_path, evaluation_name):

    print(f"\n========== {evaluation_name.upper()} ==========")

    model = YOLO(str(model_path))

    results = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=VAL_BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=False,
        verbose=True,
        project=str(EVAL_PROJECT),
        name=f"{evaluation_name}_{RUN_ID}",
        exist_ok=False
    )

    metrics = extract_metrics(results)

    for name, value in metrics.items():
        print(f"{name:12s}: {value:.4f}")

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    check_environment()

    # --------------------------------------------------------
    # STEP 1: BASELINE EVALUATION
    # --------------------------------------------------------

    print("\n========== STEP 1: ORIGINAL MODEL EVALUATION ==========")

    baseline_metrics = evaluate_model(
        BASE_MODEL,
        "original_c2a"
    )

    # --------------------------------------------------------
    # STEP 2: LOAD ORIGINAL CHECKPOINT
    # --------------------------------------------------------

    print("\n========== STEP 2: LOAD ORIGINAL CHECKPOINT ==========")

    model = YOLO(str(BASE_MODEL))

    print("Original C2A model loaded.")
    print("Failed PDD checkpoint will NOT be used.")

    # --------------------------------------------------------
    # STEP 3: FINE-TUNE
    # --------------------------------------------------------

    print("\n========== STEP 3: FINE-TUNING ==========")

    train_results = model.train(

        data=str(DATA_YAML),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,

        # Very conservative fine-tuning
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        lrf=0.1,
        weight_decay=0.0005,
        warmup_epochs=1,

        # Avoid aggressive augmentations
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.03,
        scale=0.1,
        fliplr=0.5,

        # Training safety
        patience=5,
        amp=True,
        cache=False,
        save=True,
        save_period=1,
        val=True,
        plots=True,

        seed=42,
        deterministic=True,

        project=str(TRAIN_PROJECT),
        name=EXPERIMENT_NAME,
        exist_ok=False
    )

    # --------------------------------------------------------
    # STEP 4: FIND BEST CHECKPOINT
    # --------------------------------------------------------

    print("\n========== STEP 4: BEST CHECKPOINT ==========")

    save_dir = Path(train_results.save_dir)

    best_model = save_dir / "weights" / "best.pt"

    if not best_model.is_file():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_model}"
        )

    print("Best model:", best_model)

    # --------------------------------------------------------
    # STEP 5: AFTER-TRAINING EVALUATION
    # --------------------------------------------------------

    print("\n========== STEP 5: AFTER-TRAINING EVALUATION ==========")

    after_metrics = evaluate_model(
        best_model,
        "hard_negative_v2"
    )

    # --------------------------------------------------------
    # STEP 6: COMPARISON
    # --------------------------------------------------------

    print("\n========== STEP 6: BEFORE / AFTER ==========")

    comparison = {}

    for metric in baseline_metrics:

        before = baseline_metrics[metric]
        after = after_metrics[metric]

        difference = after - before

        comparison[metric] = {
            "before": before,
            "after": after,
            "difference": difference
        }

        print(
            f"{metric:12s} | "
            f"Before: {before:.4f} | "
            f"After: {after:.4f} | "
            f"Change: {difference:+.4f}"
        )

    # --------------------------------------------------------
    # STEP 7: SAVE REPORT
    # --------------------------------------------------------

    report_dir = EVAL_PROJECT / EXPERIMENT_NAME
    report_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": EXPERIMENT_NAME,
        "original_model": str(BASE_MODEL),
        "fine_tuned_model": str(best_model),
        "dataset": str(DATA_YAML),
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "baseline": baseline_metrics,
        "fine_tuned": after_metrics,
        "comparison": comparison
    }

    report_path = report_dir / "comparison_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n========== EXPERIMENT COMPLETE ==========")
    print("Original model preserved:", BASE_MODEL)
    print("New model:", best_model)
    print("Comparison report:", report_path)


if __name__ == "__main__":
    freeze_support()
    main()
