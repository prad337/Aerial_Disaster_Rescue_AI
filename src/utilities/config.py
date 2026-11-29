"""Path resolution and YAML configuration helpers."""

from pathlib import Path
import os
import yaml


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


def load_model_config(config_path: Path | None = None) -> dict:
    """Load default inference, tiling, and priority-grid settings."""
    root = get_project_root()
    path = config_path or (root / "configs" / "model_config.yaml")
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def resolve_model_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve the final fine-tuned model checkpoint path."""
    if explicit_path:
        return Path(explicit_path)

    env_path = os.environ.get("AEROSAR_MODEL_PATH")
    if env_path:
        return Path(env_path)

    root = get_project_root()
    cfg = load_model_config().get("model", {})
    primary = root / cfg.get("final_checkpoint", "training/final_model/best.pt")
    if primary.is_file():
        return primary

    legacy = root / cfg.get(
        "legacy_checkpoint",
        "training/c2a_experiments/v3_c2a_finetune_960-9/weights/best.pt",
    )
    if legacy.is_file():
        return legacy

    return primary


def resolve_c2a_dataset_dir(default_rel: str = "data/C2A_Dataset/new_dataset3") -> Path:
    """Resolve the C2A dataset root from C2A_DATASET_DIR, configs/c2a_dataset.yaml, or default."""
    env_dir = os.environ.get("C2A_DATASET_DIR")
    if env_dir:
        return Path(env_dir)

    root = get_project_root()
    yaml_path = root / "configs" / "c2a_dataset.yaml"
    if yaml_path.is_file():
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if data.get("path"):
            candidate = Path(data["path"])
            return candidate if candidate.is_absolute() else (root / candidate)

    return root / default_rel


def resolve_pdd_dataset_dir(default_rel: str = "data/pdd_yolo") -> Path:
    """Resolve the PDD YOLO dataset directory from PDD_DATASET_DIR or configs/pdd_dataset.yaml."""
    env_dir = os.environ.get("PDD_DATASET_DIR")
    if env_dir:
        return Path(env_dir)

    root = get_project_root()
    yaml_path = root / "configs" / "pdd_dataset.yaml"
    if yaml_path.is_file():
        with yaml_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if data.get("path"):
            candidate = Path(data["path"])
            return candidate if candidate.is_absolute() else (root / candidate)

    return root / default_rel


def resolve_baseline_model_path() -> Path:
    """Resolve the external baseline YOLO checkpoint if configured or present locally."""
    env_path = os.environ.get("AEROSAR_BASELINE_MODEL_PATH")
    if env_path:
        return Path(env_path)

    return (
        Path.home()
        / "runs"
        / "detect"
        / "results"
        / "training"
        / "person_baseline-3"
        / "weights"
        / "best.pt"
    )
