
from pathlib import Path
from datetime import datetime
from multiprocessing import freeze_support
import json
import torch
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BASE_MODEL = (
    ROOT / "training" / "c2a_experiments"
    / "v3_c2a_finetune_960-9"
    / "weights" / "best.pt"
)

PDD_YAML = (
    ROOT / "datasets" / "pdd_hard_negative_yolo"
    / "pdd_hard_negative.yaml"
)

C2A_YAML = ROOT / "c2a_dataset.yaml"

TRAIN_PROJECT = ROOT / "training" / "hard_negative_experiments"
EVAL_PROJECT = ROOT / "evaluation" / "c2a_hard_negative"

# Training settings
EPOCHS = 5
IMAGE_SIZE = 960
TRAIN_BATCH = 2
VAL_BATCH = 2
DEVICE = 0
LEARNING_RATE = 0.0001

# Windows multiprocessing safety
WORKERS = 0

# Each execution gets a separate output directory
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
EXPERIMENT_NAME = f"c2a_pdd_hn_{RUN_ID}"


# ============================================================
# CHECK REQUIRED FILES
# ============================================================

def check_files():

    required_files = [
        BASE_MODEL,
        PDD_YAML,
        C2A_YAML
    ]

    for path in required_files:

        if not path.exists():
            raise FileNotFoundError(
                f"\nRequired file not found:\n{path}"
            )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not detected. "
            "Stopping experiment."
        )

    print("\n========== ENVIRONMENT ==========")
    print("Python GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Base model:", BASE_MODEL)
    print("PDD dataset:", PDD_YAML)
    print("C2A evaluation dataset:", C2A_YAML)
    print("Windows workers:", WORKERS)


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
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(model_path, evaluation_name):

    print(f"\n========== EVALUATING: {evaluation_name} ==========")

    model = YOLO(str(model_path))

    results = model.val(
        data=str(C2A_YAML),
        split="val",
        imgsz=IMAGE_SIZE,
        batch=VAL_BATCH,
        device=DEVICE,

        # Critical Windows fix
        workers=WORKERS,

        plots=False,
        verbose=True,
        project=str(EVAL_PROJECT),
        name=f"{evaluation_name}_{RUN_ID}",
        exist_ok=False
    )

    metrics = extract_metrics(results)

    print(f"\n{evaluation_name.upper()} METRICS")

    for metric, value in metrics.items():
        print(f"{metric:12s}: {value:.4f}")

    return metrics


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    check_files()

    # --------------------------------------------------------
    # STEP 1: BASELINE EVALUATION
    # --------------------------------------------------------

    print("\n\n========== STEP 1: BASELINE EVALUATION ==========")

    baseline_metrics = evaluate_model(
        BASE_MODEL,
        "baseline"
    )

    # --------------------------------------------------------
    # STEP 2: LOAD ORIGINAL MODEL
    # --------------------------------------------------------

    print("\n\n========== STEP 2: LOAD ORIGINAL C2A MODEL ==========")

    model = YOLO(str(BASE_MODEL))

    print("Original C2A checkpoint loaded.")
    print("Original checkpoint will not be modified.")

    # --------------------------------------------------------
    # STEP 3: FINE-TUNING
    # --------------------------------------------------------

    print("\n\n========== STEP 3: FINE-TUNING ==========")

    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", TRAIN_BATCH)
    print("Learning rate:", LEARNING_RATE)
    print("Device:", DEVICE)

    train_results = model.train(

        data=str(PDD_YAML),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=TRAIN_BATCH,
        device=DEVICE,

        # Critical Windows fix
        workers=WORKERS,

        # Conservative optimization
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        lrf=0.1,
        weight_decay=0.0005,
        warmup_epochs=1,

        # Conservative augmentation
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.2,
        fliplr=0.5,

        # Training controls
        patience=3,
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

    print("\n\n========== STEP 4: CHECKPOINT ==========")

    save_dir = Path(train_results.save_dir)

    best_model = save_dir / "weights" / "best.pt"

    if not best_model.exists():
        raise FileNotFoundError(
            f"Fine-tuned best checkpoint not found:\n{best_model}"
        )

    print("Fine-tuned checkpoint:", best_model)

    # --------------------------------------------------------
    # STEP 5: POST-TRAINING EVALUATION
    # --------------------------------------------------------

    print("\n\n========== STEP 5: AFTER-TRAINING EVALUATION ==========")

    after_metrics = evaluate_model(
        best_model,
        "after_finetuning"
    )

    # --------------------------------------------------------
    # STEP 6: BEFORE / AFTER COMPARISON
    # --------------------------------------------------------

    print("\n\n========== STEP 6: COMPARISON ==========")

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

    report = {
        "experiment": EXPERIMENT_NAME,
        "base_model": str(BASE_MODEL),
        "fine_tuned_model": str(best_model),
        "training_dataset": str(PDD_YAML),
        "evaluation_dataset": str(C2A_YAML),
        "epochs_requested": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": TRAIN_BATCH,
        "learning_rate": LEARNING_RATE,
        "baseline": baseline_metrics,
        "fine_tuned": after_metrics,
        "comparison": comparison
    }

    report_dir = EVAL_PROJECT / EXPERIMENT_NAME
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "comparison_report.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n\n========== EXPERIMENT COMPLETE ==========")

    print("Original model:", BASE_MODEL)
    print("New model:", best_model)
    print("Comparison report:", report_path)

    print("\nOriginal C2A model remains untouched.")
    print("Do not replace the original checkpoint yet.")
    print("Tiny-person recall still requires separate evaluation.")


# ============================================================
# WINDOWS ENTRY POINT
# ============================================================

if __name__ == "__main__":

    freeze_support()
    main()
