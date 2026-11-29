#!/usr/bin/env python
"""
Phase 3 fine-tuning: aerial disaster person detection.

Safeguards:
- Verifies the baseline checkpoint SHA-256 before training.
- Refuses to run if the destination experiment directory already exists.
- Uses the verified-only train/validation lists.
- Writes a run manifest and a final status report.
- Does not modify the baseline checkpoint.

Run from the project root:
    .\.venv_win\Scripts\Activate.ps1
    python phase3_train.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Fixed project configuration — reviewed before training.
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASELINE_CHECKPOINT = (
    PROJECT_ROOT
    / "training"
    / "disaster_rescue_v2-4"
    / "weights"
    / "best.pt"
)

DATA_YAML = PROJECT_ROOT / "verified_only.yaml"

TRAIN_LIST = PROJECT_ROOT / "verified_only_train.txt"
VAL_LIST = PROJECT_ROOT / "verified_only_val.txt"

RUN_NAME = "disaster_rescue_v3_finetune_960"
TRAINING_ROOT = PROJECT_ROOT / "training"
RUN_DIR = TRAINING_ROOT / RUN_NAME

EXPECTED_BASELINE_SHA256 = (
    "f97d20a1b20173a52c4e8b20dddad7f07dd9e3270caffa32e5c66e3206d3cf3d"
)

TRAIN_ARGS = {
    "data": str(DATA_YAML),
    "epochs": 40,
    "patience": 15,
    "imgsz": 960,
    "batch": 4,
    "nbs": 16,
    "device": 0,
    "workers": 2,
    "optimizer": "AdamW",
    "lr0": 0.0005,
    "lrf": 0.1,
    "warmup_epochs": 1.0,
    "warmup_bias_lr": 0.0,
    "mosaic": 1.0,
    "mixup": 0.0,
    "scale": 0.5,
    "close_mosaic": 8,
    "cache": False,
    "seed": 0,
    "deterministic": True,
    "amp": True,
    "plots": True,
    "save": True,
    "save_period": 5,
    "val": True,
    "project": str(TRAINING_ROOT),
    "name": RUN_NAME,
    "exist_ok": False,
    "verbose": True,
}

# ---------------------------------------------------------------------------
# Utility functions.
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def validate_inputs() -> str:
    if not PROJECT_ROOT.is_dir():
        raise FileNotFoundError(f"Project root not found: {PROJECT_ROOT}")

    required_files = [
        BASELINE_CHECKPOINT,
        DATA_YAML,
        TRAIN_LIST,
        VAL_LIST,
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required input file(s) missing:\n  - " + "\n  - ".join(missing)
        )

    if RUN_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing experiment directory:\n{RUN_DIR}"
        )

    actual_hash = sha256_file(BASELINE_CHECKPOINT)
    if actual_hash.lower() != EXPECTED_BASELINE_SHA256.lower():
        raise RuntimeError(
            "Baseline checkpoint SHA-256 does not match the pre-flight report.\n"
            f"Expected: {EXPECTED_BASELINE_SHA256}\n"
            f"Actual:   {actual_hash}\n"
            "No training was started."
        )

    return actual_hash


def main() -> int:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    print("=" * 78)
    print("PHASE 3 — CONTROLLED FINE-TUNING")
    print("=" * 78)
    print(f"Project:    {PROJECT_ROOT}")
    print(f"Checkpoint: {BASELINE_CHECKPOINT}")
    print(f"Dataset:    {DATA_YAML}")
    print(f"Output:     {RUN_DIR}")
    print("\nTraining configuration:")
    for key, value in TRAIN_ARGS.items():
        print(f"  {key}: {value}")

    # All safety checks occur before importing/loading the model or training.
    baseline_hash_before = validate_inputs()
    print(f"\n[PASS] Baseline SHA-256 verified: {baseline_hash_before}")
    print("[PASS] Destination run directory does not exist.")
    print("[PASS] Required dataset and split files exist.")

    # Check CUDA and package versions before making the run directory.
    import torch
    import ultralytics
    from ultralytics import YOLO

    print(f"\nPython:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"CUDA:        {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. No training was started.")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU 0:       {gpu_name}")

    if "RTX 4050" not in gpu_name:
        print(
            "[WARNING] GPU name differs from the pre-flight report. "
            "Review before proceeding."
        )

    manifest = {
        "experiment": RUN_NAME,
        "started_at": started_at,
        "project_root": str(PROJECT_ROOT),
        "baseline_checkpoint": str(BASELINE_CHECKPOINT),
        "baseline_sha256_before": baseline_hash_before,
        "dataset_yaml": str(DATA_YAML),
        "train_list": str(TRAIN_LIST),
        "validation_list": str(VAL_LIST),
        "python": sys.version,
        "pytorch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": gpu_name,
        "train_args": TRAIN_ARGS,
        "status": "starting",
    }

    # Create a small audit directory outside the Ultralytics run folder.
    audit_dir = PROJECT_ROOT / "audit_outputs" / RUN_NAME
    audit_dir.mkdir(parents=True, exist_ok=False)
    write_json(audit_dir / "run_manifest.json", manifest)

    try:
        print("\nLoading baseline model...")
        model = YOLO(str(BASELINE_CHECKPOINT))

        print("\nStarting Phase 3 training. Keep the laptop plugged in.")
        print("Monitor GPU temperature and VRAM during the first few epochs.")
        results = model.train(**TRAIN_ARGS)

        completed_at = datetime.now().astimezone().isoformat(timespec="seconds")
        baseline_hash_after = sha256_file(BASELINE_CHECKPOINT)

        if baseline_hash_after != baseline_hash_before:
            raise RuntimeError(
                "Baseline checkpoint hash changed during training. "
                "Investigate immediately."
            )

        manifest.update(
            {
                "status": "completed",
                "completed_at": completed_at,
                "baseline_sha256_after": baseline_hash_after,
                "baseline_unchanged": True,
                "results_save_dir": str(getattr(results, "save_dir", RUN_DIR)),
                "best_checkpoint": str(RUN_DIR / "weights" / "best.pt"),
                "last_checkpoint": str(RUN_DIR / "weights" / "last.pt"),
            }
        )
        write_json(audit_dir / "run_manifest.json", manifest)

        print("\n" + "=" * 78)
        print("PHASE 3 TRAINING FINISHED")
        print("=" * 78)
        print(f"Run directory:     {RUN_DIR}")
        print(f"Best checkpoint:   {RUN_DIR / 'weights' / 'best.pt'}")
        print(f"Last checkpoint:   {RUN_DIR / 'weights' / 'last.pt'}")
        print(f"Audit manifest:    {audit_dir / 'run_manifest.json'}")
        print(f"Baseline unchanged: {baseline_hash_after == baseline_hash_before}")
        print("\nDo not evaluate on the official test set yet. First inspect the")
        print("training curves and validation results, then run the planned")
        print("controlled comparison.")
        return 0

    except Exception as exc:
        failed_at = datetime.now().astimezone().isoformat(timespec="seconds")
        manifest.update(
            {
                "status": "failed",
                "failed_at": failed_at,
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        try:
            manifest["baseline_sha256_after_failure"] = sha256_file(
                BASELINE_CHECKPOINT
            )
            manifest["baseline_unchanged_after_failure"] = (
                manifest["baseline_sha256_after_failure"] == baseline_hash_before
            )
        except Exception as hash_exc:
            manifest["baseline_hash_check_error"] = str(hash_exc)

        write_json(audit_dir / "run_manifest.json", manifest)

        print("\n" + "=" * 78, file=sys.stderr)
        print("PHASE 3 TRAINING FAILED", file=sys.stderr)
        print("=" * 78, file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)

        message = str(exc).lower()
        if "out of memory" in message or "cuda error: out of memory" in message:
            print(
                "\nCUDA OUT OF MEMORY: training stopped. Do not delete the run "
                "folder or change settings yet. Send the complete traceback and "
                "the audit manifest so we can decide whether a safe batch-size "
                "adjustment is needed.",
                file=sys.stderr,
            )
        else:
            print(
                "\nSend the complete traceback and the audit manifest before "
                "retrying. Do not reuse this run directory.",
                file=sys.stderr,
            )

        print(f"\nAudit manifest: {audit_dir / 'run_manifest.json'}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
