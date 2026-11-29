# Preservation Archive Inventory (`Aerial_Disaster_Rescue_AI_Archive.zip`)

- **Archive path**: `C:\Users\PRADEEP\Documents\Aerial_Disaster_Rescue_AI_Archive.zip`
- **Total archived files**: `5,210`
- **Uncompressed size**: `2,516.91 MB` (`2.517 GB`)
- **Compressed ZIP size**: `2,308.20 MB` (`2.308 GB`)
- **Original source preserved untouched**: `C:\Users\PRADEEP\Documents\Aerial_Disaster_Rescue_AI`

---

## 1. Included in `Aerial_Disaster_Rescue_AI_Archive.zip`

| Category | Source Path / Contents | Purpose |
|---|---|---|
| **Final fine-tuned model** | `training/c2a_experiments/v3_c2a_finetune_960-9/weights/best.pt` (`5.55 MB`) | Final C2A fine-tuned YOLO11n `person` detector |
| **Key stage checkpoints** | `training/disaster_rescue_v3_finetune_960/weights/best.pt` (`5.42 MB`), `training/disaster_rescue_v2-4/weights/best.pt` (`19.17 MB`), `training/disaster_rescue_v2-3/weights/best.pt` (`5.37 MB`), `training/hard_negative_experiments/*/weights/best.pt` (`5.55 MB` each) | Stage-1 PDD fine-tuned model, V2 baselines, and hard-negative comparison checkpoints |
| **External baseline model** | `external_baseline_model/person_baseline-3_best.pt` (`5.48 MB`, copied from `$HOME/runs/detect/results/training/person_baseline-3/weights/best.pt`) | Original baseline checkpoint used in baseline vs. fine-tuned comparisons |
| **FP comparison evidence** | `evaluation/fp_comparison_20261125_095622/` (`4,072` files, `~2.22 GB`, including all `4,070` PNG overlays + `5` CSVs) | Full visual and tabular false-positive comparison between original C2A and hard-negative v2 models |
| **Evaluation & results** | `evaluation/` (all remaining metrics, SAHI, conf/NMS sweep, baseline comparisons), `results/` (curves, confusion matrices, `tiled_test_evaluation`), `testing/` | Complete historical benchmark evidence and visual outputs |
| **Dataset audits & provenance** | `audit_reports/` (including `87.29 MB` `c2a_box_audit.csv`, image/label audits, summaries) & `audit_outputs/` (`158` files including montages and provenance reports) | Complete C2A and PDD dataset leakage/provenance and bounding-box audit evidence |
| **External PDD subsets** | `external_eval/` (`19.21 MB`) and `external_test/` (`29.30 MB`) | Annotated external PDD evaluation subsets excluded from GitHub |
| **Training records & scripts** | All root `.py` scripts, `dashboard.py`, `aerosar_app_visualization.py`, `training/*.py`, `training/scripts/*.py`, `training/**/args.yaml`, `results.csv`, curves, `visual_test_samples/`, `rescue_priority_heatmaps/` | Reproducibility scripts, configs, and training logs |
| **Configuration & docs** | `.gitignore`, `LICENSE`, `README.md`, `requirements.txt`, `*.yaml`, `verified_only_*.txt`, `PHASE2_COMPLETION_README.txt`, `project_inventory.txt`, `project_structure.txt`, root sample images | Original configuration and documentation records |

---

## 2. Excluded from `Aerial_Disaster_Rescue_AI_Archive.zip` (and Why)

| Excluded Item | Approximate Size | Reason Excluded |
|---|---:|---|
| `.git/` | `1.49 GB` | Git object history; excluded per preservation rules |
| `.venv_win/` and `.venv/` | `5.66 GB` + `34.8 MB` | Reproducible Python virtual environments (`requirements.txt` replaces them) |
| `__pycache__/`, `*.pyc`, `*.cache` | `< 10 MB` | Regenerable Python bytecode and Ultralytics label caches |
| `datasets/` (`c2a_hard_negative_*`, `pdd_hard_negative_*`) | `4.11 GB` | Generated hard-negative YOLO training crop datasets (reproducible from scripts) |
| External `C2A_Dataset/new_dataset3` | External | Private/local full dataset stored outside repo |
| `assets.zip` | `3.91 GB` | Redundant earlier full-folder zip snapshot containing `Post-Disaster-Dataset-main` |
| `Post-Disaster-Dataset-main.zip` | `225.39 MB` | Raw dataset archive |
| `training/disaster_rescue_v3_finetune_960.zip` | `170.20 MB` | Redundant zip of `training/disaster_rescue_v3_finetune_960/` (already archived directly) |
| `new folder.zip` & `archive_new_folder_backup/` | `5.28 MB` + `6.17 MB` | Duplicate backup of root scripts already archived directly |
| Intermediate `epoch*.pt`, `last.pt`, `yolo11n.pt`, `yolov8s.pt` | `~450 MB` | Intermediate per-epoch checkpoints and publicly downloadable base weights (`best.pt` weights are preserved) |
| `training/**/train_batch*.jpg` & `val_batch*.jpg` | `~15 MB` | Ultralytics training batch mosaics (summary plots and `results.csv` are preserved) |
