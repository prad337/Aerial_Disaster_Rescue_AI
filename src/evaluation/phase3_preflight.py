"""
phase3_preflight.py — read-only preflight for the Phase 3 fine-tune.
This script does NOT train, update weights, or modify images/labels.

Run from the project root with the project's virtual environment active:
    python phase3_preflight.py --vram

Optional:
    python phase3_preflight.py
    python phase3_preflight.py --batches 2 3 4
    python phase3_preflight.py --yaml verified_only.yaml --model training/disaster_rescue_v2-4/weights/best.pt

It writes a timestamped report under audit_outputs/.
Existing Ultralytics label caches are copied to the report folder before training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

try:
    import yaml
except ImportError:
    yaml = None

PROJECT = Path(__file__).resolve().parent
IMG_FORMATS = {
    "bmp", "dng", "jpeg", "jpg", "mpo", "png", "tif", "tiff",
    "webp", "pfm", "heic",
}
SMALL_AREA = 32 * 32
MEDIUM_AREA = 96 * 96

LINES: list[str] = []
RESULTS: list[dict] = []


def log(message: str = "") -> None:
    LINES.append(message)
    print(message, flush=True)


def verdict(name: str, status: str, detail: str = "") -> None:
    RESULTS.append({"check": name, "status": status, "detail": detail})
    log(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(path: str | Path) -> str:
    """Normalised absolute path for duplicate and overlap comparisons."""
    return os.path.normcase(os.path.abspath(os.path.normpath(str(path))))


def image_to_label_path(image_path: str | Path) -> Path:
    """
    Match Ultralytics img2label_paths:
    replace the LAST path component '/images/' with '/labels/'.
    """
    value = str(image_path)
    native = os.sep
    image_token = f"{native}images{native}"
    label_token = f"{native}labels{native}"
    if image_token not in value:
        raise ValueError(f"Image path has no '{image_token}' segment: {value}")
    value = value.rsplit(image_token, 1)[0] + label_token + value.rsplit(image_token, 1)[1]
    return Path(str(Path(value).with_suffix(".txt")))


def read_image_list(list_path: Path) -> tuple[list[str], list[str]]:
    """
    Match Ultralytics list-file handling for absolute entries:
    read lines, resolve './' entries relative to list parent, normalise separators,
    filter to supported image extensions, then sort.
    """
    raw_lines = list_path.read_text(encoding="utf-8-sig").splitlines()
    lines = [line.strip() for line in raw_lines if line.strip()]
    parent = str(list_path.parent.resolve()) + os.sep
    resolved_entries = [
        line.replace("./", parent, 1) if line.startswith("./") else line
        for line in lines
    ]
    image_entries = [
        entry.replace("/", os.sep)
        for entry in resolved_entries
        if entry.rsplit(".", 1)[-1].lower() in IMG_FORMATS
    ]
    return lines, sorted(image_entries)


def analyse_split(
    split_name: str,
    list_path: Path,
    expected: dict[str, int],
) -> tuple[list[str], dict]:
    lines, files = read_image_list(list_path)
    log(f"\n[{split_name.upper()}] {list_path}")
    log(
        f"  non-empty lines={len(lines)} | image entries={len(files)} | "
        f"duplicate image entries={len(files) - len(set(canonical(x) for x in files))}"
    )

    missing_images: list[str] = []
    missing_labels: list[str] = []
    malformed_lines: list[str] = []
    invalid_class_lines: list[str] = []
    invalid_box_lines: list[str] = []
    persons = small = medium = large = empty_labels = 0

    for image_name in files:
        image_path = Path(image_name)
        if not image_path.is_file():
            missing_images.append(image_name)
            continue

        try:
            label_path = image_to_label_path(image_path)
        except ValueError:
            missing_labels.append(f"{image_name} [cannot derive label path]")
            continue

        if not label_path.is_file():
            missing_labels.append(f"{image_name} -> {label_path}")
            continue

        with Image.open(image_path) as image:
            width, height = image.size

        person_count = 0
        for line_number, line in enumerate(
            label_path.read_text(encoding="utf-8-sig", errors="replace").splitlines(), 1
        ):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                malformed_lines.append(f"{label_path}:{line_number}: expected 5 values, got {len(parts)}")
                continue
            try:
                class_float, xc, yc, bw, bh = map(float, parts)
            except ValueError:
                malformed_lines.append(f"{label_path}:{line_number}: non-numeric value")
                continue

            if not class_float.is_integer() or int(class_float) != 0:
                invalid_class_lines.append(f"{label_path}:{line_number}: class={class_float}")
                continue

            values = (xc, yc, bw, bh)
            if (
                not all(math.isfinite(v) for v in values)
                or not (0.0 <= xc <= 1.0)
                or not (0.0 <= yc <= 1.0)
                or not (0.0 < bw <= 1.0)
                or not (0.0 < bh <= 1.0)
                or xc - bw / 2 < -1e-6
                or yc - bh / 2 < -1e-6
                or xc + bw / 2 > 1.000001
                or yc + bh / 2 > 1.000001
            ):
                invalid_box_lines.append(f"{label_path}:{line_number}: xywh={values}")
                continue

            area_px = bw * width * bh * height
            persons += 1
            person_count += 1
            if area_px < SMALL_AREA:
                small += 1
            elif area_px < MEDIUM_AREA:
                medium += 1
            else:
                large += 1

        if person_count == 0:
            empty_labels += 1

    info = {
        "images": len(files),
        "persons": persons,
        "small": small,
        "medium": medium,
        "large": large,
        "empty_labels": empty_labels,
        "missing_images": len(missing_images),
        "missing_labels": len(missing_labels),
        "malformed_lines": len(malformed_lines),
        "invalid_class_lines": len(invalid_class_lines),
        "invalid_box_lines": len(invalid_box_lines),
        "duplicate_images": len(files) - len(set(canonical(x) for x in files)),
    }
    log(
        f"  boxes={persons} (small={small}, medium={medium}, large={large}) | "
        f"empty-label images={empty_labels}"
    )
    log(
        f"  missing images={len(missing_images)} | missing labels={len(missing_labels)} | "
        f"malformed={len(malformed_lines)} | invalid class={len(invalid_class_lines)} | "
        f"invalid boxes={len(invalid_box_lines)}"
    )

    no_missing = not missing_images and not missing_labels
    no_bad_labels = not malformed_lines and not invalid_class_lines and not invalid_box_lines
    no_duplicates = info["duplicate_images"] == 0
    verdict(
        f"{split_name}: all images and label files exist",
        "PASS" if no_missing else "FAIL",
        f"{len(missing_images)} missing images; {len(missing_labels)} missing labels",
    )
    verdict(
        f"{split_name}: labels are valid single-class YOLO boxes",
        "PASS" if no_bad_labels else "FAIL",
        f"{len(malformed_lines)} malformed; {len(invalid_class_lines)} wrong class; "
        f"{len(invalid_box_lines)} invalid boxes",
    )
    verdict(
        f"{split_name}: no duplicate image entries",
        "PASS" if no_duplicates else "FAIL",
        f"{info['duplicate_images']} duplicate entries",
    )

    count_keys = ("images", "persons", "small", "medium", "large")
    mismatches = {
        key: {"found": info[key], "expected": expected[key]}
        for key in count_keys
        if info[key] != expected[key]
    }
    verdict(
        f"{split_name}: counts match the verified split",
        "PASS" if not mismatches else "FAIL",
        json.dumps(mismatches) if mismatches else str({k: info[k] for k in count_keys}),
    )

    if missing_images:
        log("  First missing images: " + " | ".join(missing_images[:3]))
    if missing_labels:
        log("  First missing labels: " + " | ".join(missing_labels[:3]))
    if malformed_lines:
        log("  First malformed labels: " + " | ".join(malformed_lines[:3]))
    if invalid_class_lines:
        log("  First wrong-class labels: " + " | ".join(invalid_class_lines[:3]))
    if invalid_box_lines:
        log("  First invalid boxes: " + " | ".join(invalid_box_lines[:3]))

    return files, info


def optimizer_step_estimate(
    images: int, batch: int, nbs: int, epochs: int
) -> dict:
    batches_per_epoch = math.ceil(images / batch)
    accumulate = max(round(nbs / batch), 1)
    return {
        "batches_per_epoch": batches_per_epoch,
        "accumulate": accumulate,
        "effective_batch_approx": batch * accumulate,
        "optimizer_steps_per_epoch_approx": math.ceil(batches_per_epoch / accumulate),
        "optimizer_steps_total_approx": math.ceil(batches_per_epoch / accumulate) * epochs,
        "nbs": nbs,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml", default=str(PROJECT / "verified_only.yaml"))
    parser.add_argument(
        "--model",
        default=str(PROJECT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt"),
    )
    parser.add_argument("--name", default="disaster_rescue_v3_finetune_960")
    parser.add_argument("--official", default=str(PROJECT / "Post-Disaster-Dataset-main"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--vram", action="store_true")
    parser.add_argument("--batches", type=int, nargs="+", default=[2, 3, 4])
    args = parser.parse_args()

    output_dir = PROJECT / "audit_outputs" / f"phase3_preflight_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    log("=" * 76)
    log("PHASE 3 PRE-FLIGHT — READ ONLY; NO TRAINING OR WEIGHT UPDATES")
    log("=" * 76)
    log(f"Project: {PROJECT}")
    log(f"Output : {output_dir}")

    summary: dict = {}
    torch = None
    ultralytics = None

    # 1. Environment
    log("\n1. ENVIRONMENT")
    log(f"Python {platform.python_version()} | {platform.platform()}")
    try:
        import torch as torch_module
        torch = torch_module
        log(f"PyTorch {torch.__version__} | CUDA available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            gpu_info = {
                "name": torch.cuda.get_device_name(0),
                "total_MiB": round(total_bytes / 2**20),
                "free_MiB_at_start": round(free_bytes / 2**20),
            }
            summary["gpu"] = gpu_info
            log(
                f"GPU {gpu_info['name']} | total={gpu_info['total_MiB']} MiB | "
                f"free at start={gpu_info['free_MiB_at_start']} MiB"
            )
            verdict("CUDA device 0 available", "PASS")
        else:
            verdict("CUDA device 0 available", "FAIL", "CUDA is not available")
    except Exception as exc:
        verdict("PyTorch importable", "FAIL", f"{type(exc).__name__}: {exc}")

    try:
        import ultralytics as ultralytics_module
        ultralytics = ultralytics_module
        log(f"Ultralytics {ultralytics.__version__}")
        verdict(
            "Ultralytics version",
            "PASS" if ultralytics.__version__ == "8.4.175" else "WARN",
            ultralytics.__version__,
        )
    except Exception as exc:
        verdict("Ultralytics importable", "FAIL", f"{type(exc).__name__}: {exc}")

    # 2. Baseline checkpoint
    log("\n2. BASELINE CHECKPOINT")
    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        verdict("baseline best.pt exists", "FAIL", str(model_path))
    else:
        digest = sha256_file(model_path)
        summary["baseline_checkpoint"] = {
            "path": str(model_path),
            "sha256": digest,
            "bytes": model_path.stat().st_size,
        }
        log(f"Checkpoint: {model_path}")
        log(f"Size: {model_path.stat().st_size:,} bytes")
        log(f"SHA-256: {digest}")
        verdict("baseline best.pt exists; SHA-256 recorded", "PASS")

        if torch is not None:
            try:
                checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
                checkpoint_model = checkpoint.get("ema") or checkpoint.get("model")
                checkpoint_args = checkpoint.get("train_args") or {}
                class_count = getattr(checkpoint_model, "nc", None)
                class_names = getattr(checkpoint_model, "names", None)
                log(
                    f"Checkpoint epoch={checkpoint.get('epoch')} | "
                    f"best_fitness={checkpoint.get('best_fitness')} | "
                    f"classes={class_count} | names={class_names}"
                )
                log(
                    f"Original training args: imgsz={checkpoint_args.get('imgsz')}, "
                    f"batch={checkpoint_args.get('batch')}, "
                    f"epochs={checkpoint_args.get('epochs')}, "
                    f"optimizer={checkpoint_args.get('optimizer')}"
                )
                verdict(
                    "checkpoint is a single-class person detector",
                    "PASS" if class_count == 1 else "FAIL",
                    str(class_names),
                )
                verdict(
                    "checkpoint optimizer state",
                    "PASS" if checkpoint.get("optimizer") is None else "WARN",
                    "No optimizer state; fine-tuning will initialise a fresh optimizer."
                    if checkpoint.get("optimizer") is None
                    else "Optimizer state exists; training script must intentionally start a new run.",
                )
            except Exception as exc:
                verdict("checkpoint metadata readable", "WARN", f"{type(exc).__name__}: {exc}")

    # 3. Run directory
    log("\n3. NEW RUN DIRECTORY")
    run_dir = PROJECT / "training" / args.name
    verdict(
        "new experiment directory does not already exist",
        "PASS" if not run_dir.exists() else "WARN",
        str(run_dir) if not run_dir.exists() else "It exists; choose a new unique --name to avoid auto-increment ambiguity.",
    )

    # 4. YAML and Ultralytics resolution
    log("\n4. DATASET YAML")
    yaml_path = Path(args.yaml).resolve()
    if yaml is None:
        verdict("PyYAML importable", "FAIL", "Install PyYAML in the project venv.")
        raw_yaml = None
    elif not yaml_path.is_file():
        verdict("dataset YAML exists", "FAIL", str(yaml_path))
        raw_yaml = None
    else:
        try:
            raw_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig"))
            log(f"YAML: {yaml_path}")
            log(f"Contents: {raw_yaml}")
            required = {"path", "train", "val", "names"}
            missing_keys = sorted(required - set(raw_yaml or {}))
            verdict(
                "dataset YAML contains required keys",
                "PASS" if not missing_keys else "FAIL",
                "All required keys present." if not missing_keys else f"Missing: {missing_keys}",
            )
        except Exception as exc:
            raw_yaml = None
            verdict("dataset YAML readable", "FAIL", f"{type(exc).__name__}: {exc}")

    train_list_path = None
    val_list_path = None
    if raw_yaml is not None:
        try:
            from ultralytics.data.utils import check_det_dataset
            resolved = check_det_dataset(str(yaml_path), autodownload=False)
            log(
                f"Ultralytics resolved train={resolved['train']} | "
                f"val={resolved['val']} | nc={resolved['nc']} | names={resolved['names']}"
            )
            names = resolved.get("names", {})
            correct_names = resolved.get("nc") == 1 and list(names.values()) == ["person"]
            verdict(
                "Ultralytics resolves YAML and one person class",
                "PASS" if correct_names else "FAIL",
                f"nc={resolved.get('nc')}, names={names}",
            )
            train_list_path = Path(resolved["train"]).resolve()
            val_list_path = Path(resolved["val"]).resolve()
            verdict(
                "Ultralytics train/val entries resolve to list files",
                "PASS" if train_list_path.is_file() and val_list_path.is_file() else "FAIL",
                f"train exists={train_list_path.is_file()}, val exists={val_list_path.is_file()}",
            )
        except Exception as exc:
            verdict("Ultralytics check_det_dataset", "FAIL", f"{type(exc).__name__}: {exc}")

    # 5. Split audit
    log("\n5. VERIFIED-ONLY IMAGE LISTS")
    train_files: list[str] = []
    val_files: list[str] = []
    train_info = val_info = None
    if train_list_path and val_list_path and train_list_path.is_file() and val_list_path.is_file():
        expected_train = {"images": 713, "persons": 2146, "small": 122, "medium": 817, "large": 1207}
        expected_val = {"images": 166, "persons": 432, "small": 34, "medium": 146, "large": 252}
        train_files, train_info = analyse_split("train", train_list_path, expected_train)
        val_files, val_info = analyse_split("validation", val_list_path, expected_val)

        train_set = {canonical(x) for x in train_files}
        val_set = {canonical(x) for x in val_files}
        shared = train_set & val_set
        verdict(
            "no train/validation image overlap",
            "PASS" if not shared else "FAIL",
            f"{len(shared)} shared images",
        )

        outside = [
            x for x in train_files + val_files
            if "pdd_yolo" not in Path(x).as_posix().lower().split("/")
        ]
        # More precise containment check than a substring test.
        dataset_root = (PROJECT / "pdd_yolo").resolve()
        outside = []
        for x in train_files + val_files:
            try:
                Path(x).resolve().relative_to(dataset_root)
            except ValueError:
                outside.append(x)
        verdict(
            "all listed images are inside pdd_yolo",
            "PASS" if not outside else "FAIL",
            f"{len(outside)} images outside dataset root",
        )

        summary["splits"] = {"train": train_info, "validation": val_info}
    else:
        verdict("image-list audit", "FAIL", "Could not resolve both list files.")

    # 6. Official test leakage check
    log("\n6. OFFICIAL TEST-SET IMAGE CHECK")
    official_root = Path(args.official)
    test_dir = None
    if official_root.is_dir():
        test_dir = next(
            (p for p in official_root.iterdir() if p.is_dir() and p.name.lower() == "test"),
            None,
        )
    if test_dir and train_files and val_files:
        test_hashes = set()
        for image_path in test_dir.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower().lstrip(".") in IMG_FORMATS:
                try:
                    test_hashes.add(hashlib.md5(image_path.read_bytes()).hexdigest())
                except OSError:
                    pass
        matches = []
        for name in train_files + val_files:
            image_path = Path(name)
            if image_path.is_file():
                try:
                    if hashlib.md5(image_path.read_bytes()).hexdigest() in test_hashes:
                        matches.append(name)
                except OSError:
                    pass
        verdict(
            "no byte-identical official TEST images in train/val",
            "PASS" if not matches else "FAIL",
            f"{len(matches)} matching images",
        )
        if matches:
            log("  First matches: " + " | ".join(matches[:5]))
    else:
        verdict(
            "official TEST-set comparison",
            "WARN",
            "Official test folder not found or split lists unavailable; comparison skipped.",
        )

    # 7. Label cache locations and backups
    log("\n7. ULTRALYTICS LABEL-CACHE FILES")
    cache_backup_dir = output_dir / "cache_backup"
    cache_records = []
    if train_files and val_files:
        for split_name, files in (("train", train_files), ("val", val_files)):
            try:
                cache_path = image_to_label_path(files[0]).parent.with_suffix(".cache")
                record = {"split": split_name, "path": str(cache_path), "exists": cache_path.is_file()}
                if cache_path.is_file():
                    cache_backup_dir.mkdir(parents=True, exist_ok=True)
                    destination = cache_backup_dir / f"{split_name}_{cache_path.name}"
                    shutil.copy2(cache_path, destination)
                    record["backup"] = str(destination)
                    log(f"  {split_name}: existing cache copied to {destination}")
                else:
                    log(f"  {split_name}: no existing cache at {cache_path}")
                cache_records.append(record)
            except Exception as exc:
                verdict("label cache path/backup", "WARN", f"{split_name}: {type(exc).__name__}: {exc}")
        summary["label_caches"] = cache_records
        verdict(
            "existing label caches identified/backed up",
            "PASS",
            "If present, cache copies are in this report folder. Ultralytics may regenerate caches on training.",
        )
    else:
        verdict("label cache audit", "WARN", "Skipped because image lists were not resolved.")

    # 8. Training argument validation and optimizer-step arithmetic
    log("\n8. ULTRALYTICS ARGUMENT VALIDATION AND STEP ESTIMATES")
    base = {
        "model": str(model_path),
        "data": str(yaml_path),
        "epochs": 40,
        "patience": 15,
        "imgsz": args.imgsz,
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
        "project": str(PROJECT / "training"),
        "name": args.name,
        "exist_ok": False,
    }
    variants = [
        ("batch 2, nbs 64 (default)", 2, 64),
        ("batch 2, nbs 16", 2, 16),
        ("batch 3, nbs 16", 3, 16),
        ("batch 4, nbs 16", 4, 16),
    ]
    try:
        from ultralytics.cfg import get_cfg
        for label, batch_size, nbs in variants:
            overrides = dict(base, batch=batch_size, nbs=nbs)
            try:
                cfg = get_cfg(overrides=overrides)
                verdict(
                    f"Ultralytics accepts {label}",
                    "PASS",
                    f"optimizer={cfg.optimizer}, batch={cfg.batch}, nbs={cfg.nbs}, imgsz={cfg.imgsz}",
                )
            except Exception as exc:
                verdict(f"Ultralytics accepts {label}", "FAIL", f"{type(exc).__name__}: {exc}")
    except Exception as exc:
        verdict("Ultralytics get_cfg importable", "FAIL", f"{type(exc).__name__}: {exc}")

    if train_info:
        step_summary = {}
        for label, batch_size, nbs in variants:
            estimate = optimizer_step_estimate(train_info["images"], batch_size, nbs, 40)
            step_summary[label] = estimate
            log(f"  {label}: {estimate}")
        summary["optimizer_step_estimates"] = step_summary
        verdict(
            "optimizer-step estimates calculated",
            "PASS",
            "These are estimates; Ultralytics warmup, final partial batches and trainer details can affect exact counts.",
        )

    # 9. VRAM probe: measure incremental allocated memory, not total reserved memory
    log("\n9. GPU MEMORY PROBE")
    if not args.vram:
        log("  Not requested. Add --vram to run the forward/backward probe.")
    elif torch is None or ultralytics is None or not torch.cuda.is_available() or not model_path.is_file():
        verdict("VRAM probe prerequisites", "FAIL", "Requires CUDA PyTorch, Ultralytics and existing checkpoint.")
    else:
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG

        probe_results = {}
        for batch_size in args.batches:
            net = None
            try:
                torch.cuda.empty_cache()
                free_before_model, total_bytes = torch.cuda.mem_get_info(0)

                net = YOLO(str(model_path)).model.to("cuda:0").float().train()
                for parameter in net.parameters():
                    parameter.requires_grad_(True)
                net.args = DEFAULT_CFG
                net.criterion = None

                # Establish the model-loaded baseline. This avoids counting model
                # weights as incremental activation/gradient memory.
                torch.cuda.synchronize()
                baseline_allocated = torch.cuda.memory_allocated(0)
                baseline_reserved = torch.cuda.memory_reserved(0)
                free_after_model, _ = torch.cuda.mem_get_info(0)

                torch.cuda.reset_peak_memory_stats(0)
                mode = "real detection loss"
                for iteration in range(3):
                    net.zero_grad(set_to_none=True)
                    images = torch.rand(
                        batch_size, 3, args.imgsz, args.imgsz,
                        device="cuda:0", dtype=torch.float32,
                    )
                    targets_per_image = 25
                    target_count = batch_size * targets_per_image
                    batch_data = {
                        "img": images,
                        "batch_idx": torch.arange(
                            batch_size, device="cuda:0"
                        ).repeat_interleave(targets_per_image).float(),
                        "cls": torch.zeros(target_count, 1, device="cuda:0"),
                        # Valid, small normalized xywh boxes. This is a memory
                        # probe, not an accuracy or data-quality test.
                        "bboxes": torch.cat(
                            [
                                torch.rand(target_count, 2, device="cuda:0") * 0.8 + 0.1,
                                torch.rand(target_count, 2, device="cuda:0") * 0.04 + 0.02,
                            ],
                            dim=1,
                        ),
                    }
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss, _ = net.loss(batch_data)
                        loss.sum().backward()
                    net.zero_grad(set_to_none=True)
                    del loss, images, batch_data
                    torch.cuda.synchronize()

                peak_allocated = torch.cuda.max_memory_allocated(0)
                peak_reserved = torch.cuda.max_memory_reserved(0)
                incremental_allocated = max(0, peak_allocated - baseline_allocated)
                incremental_reserved = max(0, peak_reserved - baseline_reserved)

                # Compare incremental allocated peak to memory actually free
                # after loading the model. Keep 20% headroom.
                usable_free = int(free_after_model * 0.80)
                fits = incremental_allocated <= usable_free

                result = {
                    "batch": batch_size,
                    "mode": mode,
                    "free_before_model_MiB": round(free_before_model / 2**20),
                    "free_after_model_MiB": round(free_after_model / 2**20),
                    "baseline_allocated_MiB": round(baseline_allocated / 2**20),
                    "baseline_reserved_MiB": round(baseline_reserved / 2**20),
                    "peak_allocated_total_MiB": round(peak_allocated / 2**20),
                    "peak_reserved_total_MiB": round(peak_reserved / 2**20),
                    "incremental_peak_allocated_MiB": round(incremental_allocated / 2**20),
                    "incremental_peak_reserved_MiB": round(incremental_reserved / 2**20),
                    "80pct_of_free_after_model_MiB": round(usable_free / 2**20),
                    "headroom_rule_passed": bool(fits),
                }
                probe_results[str(batch_size)] = result
                verdict(
                    f"960px batch {batch_size} memory probe",
                    "PASS" if fits else "WARN",
                    f"incremental peak allocated={result['incremental_peak_allocated_MiB']} MiB; "
                    f"80% of free-after-model={result['80pct_of_free_after_model_MiB']} MiB. "
                    "This is a probe estimate, not a guarantee for full training.",
                )
            except torch.cuda.OutOfMemoryError:
                probe_results[str(batch_size)] = {"batch": batch_size, "result": "CUDA OOM"}
                verdict(f"960px batch {batch_size} memory probe", "WARN", "CUDA OOM during probe.")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            except Exception as exc:
                probe_results[str(batch_size)] = {
                    "batch": batch_size,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                verdict(
                    f"960px batch {batch_size} memory probe",
                    "WARN",
                    f"{type(exc).__name__}: {exc}",
                )
            finally:
                if net is not None:
                    del net
                torch.cuda.empty_cache()
        summary["vram_probe"] = probe_results

    # Summary and output
    log("\n" + "=" * 76)
    log("SUMMARY")
    log("=" * 76)
    for item in RESULTS:
        log(f"  [{item['status']}] {item['check']}")
    fail_count = sum(item["status"] == "FAIL" for item in RESULTS)
    warn_count = sum(item["status"] == "WARN" for item in RESULTS)
    pass_count = sum(item["status"] == "PASS" for item in RESULTS)
    log(f"\n{pass_count} PASS | {warn_count} WARN | {fail_count} FAIL")
    if fail_count:
        log("DO NOT TRAIN until every FAIL is resolved.")
    else:
        log("No blocking FAILs detected. Review every WARN before training.")

    summary_payload = {
        "project": str(PROJECT),
        "output_dir": str(output_dir),
        "results": RESULTS,
        **summary,
    }
    (output_dir / "preflight_report.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    (output_dir / "preflight_summary.json").write_text(
        json.dumps(summary_payload, indent=2, default=str), encoding="utf-8"
    )
    print(f"\nReports saved in: {output_dir}")
    return 1 if fail_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
