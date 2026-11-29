# Research Archive Reference

To keep the GitHub repository clean, fast to clone, and compliant with GitHub file-size limits, large intermediate artifacts and dataset-derived subsets are excluded from this repository and preserved in the separate local preservation archive (`Aerial_Disaster_Rescue_AI_Archive.zip`).

## Excluded from GitHub (Preserved in `Aerial_Disaster_Rescue_AI_Archive.zip`)

1. **`evaluation/fp_comparison_20261125_095622/` PNG Overlays (`4,070` files, `~2.01 GB`)** — The five quantitative CSVs are kept in GitHub under `evaluation/comparisons/fp_comparison_20261125_095622/`.
2. **`audit_reports/c2a_box_audit.csv` (`87.29 MB`)** — Row-level geometry dump for all 360,467 C2A bounding boxes; summary TXT/JSON and image/label summaries are kept in `evaluation/audit_summaries/`.
3. **`external_eval/` (`19.21 MB`) and `external_test/` (`29.30 MB`)** — Annotated PDD image/label subsets excluded from GitHub to avoid redistributing dataset images/annotations.
4. **Key Intermediate Stage `best.pt` Checkpoints** (`disaster_rescue_v3_finetune_960/weights/best.pt`, `disaster_rescue_v2-4/weights/best.pt`, `disaster_rescue_v2-3/weights/best.pt`, hard-negative `best.pt`) — Only the final C2A checkpoint (`training/final_model/best.pt`, `5.55 MB`) is committed to GitHub.
5. **External Baseline Checkpoint (`person_baseline-3/weights/best.pt`, `5.48 MB`)** — Originally stored outside the project at `$HOME/runs/detect/results/training/person_baseline-3/weights/best.pt`; preserved in the archive and original machine if accessible.

## Excluded from Both GitHub and Archive

- `.git/` (`1.49 GB`), `.venv/` (`34.8 MB`), `.venv_win/` (`5.66 GB`), `__pycache__/`
- `datasets/` (`4.11 GB` hard-negative YOLO crops), `C2A_Dataset/new_dataset3` (external dataset)
- Redundant snapshot archives (`assets.zip` `3.91 GB`, `Post-Disaster-Dataset-main.zip` `225 MB`, `training/disaster_rescue_v3_finetune_960.zip` `170 MB`, `new folder.zip` `5.28 MB`)
- Per-epoch intermediate `epoch*.pt` weights (`~21.4 MB` each) and Ultralytics `train_batch*.jpg` / `val_batch*.jpg` previews.
