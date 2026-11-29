# Methodology

## 1. Problem Formulation

In aerial and drone imagery captured over disaster zones (earthquakes, floods, fires, and road incidents), human targets often occupy fewer than 16×16 pixels after standard downscaling. Resizing a high-resolution aerial frame directly to a fixed detector input size (e.g., 640×640 or 960×960) discards fine spatial detail, causing missed detections for small or distant people.

This project addresses small-person detection in aerial disaster imagery through a two-stage domain fine-tuning pipeline paired with overlapping tiled inference and explainable region-level review prioritisation.

## 2. Dataset Context (Excluded from GitHub)

- **Post-Disaster Dataset (PDD) — Verified Split**: Used for initial domain adaptation (`training/configs/disaster_rescue_v3_finetune_960/`). Provenance and sequence-overlap audits (`src/utilities/dataset_provenance_check.py`, `src/utilities/phase2_analyze_small_objects.py`) grouped overlapping frames into connected components so no scene leaked across train/validation splits (`713` train / `166` val images; `configs/verified_only_train.txt` and `configs/verified_only_val.txt`).
- **C2A Dataset (`C2A_Dataset/new_dataset3`)**: Used for final fine-tuning and test-set benchmarking (`configs/c2a_dataset.yaml`). Dataset audit (`evaluation/audit_summaries/c2a_audit_summary.txt`) verified `10,215` images and `360,467` single-class `person` annotations across splits:
  - `train`: `6,129` images (`215,821` boxes)
  - `val`: `2,043` images (`72,123` boxes)
  - `test`: `2,043` images (`72,523` boxes, including `17,406` Tiny boxes `<=16 px` at 960-pixel normalized scale)

## 3. Model & Fine-Tuning Pipeline

1. **Architecture**: Ultralytics **YOLO11n** (`person` single-class detector; checkpoint size `5.55 MB`).
2. **Stage 1 — PDD Adaptation (`disaster_rescue_v3_finetune_960`)**: Fine-tuned from `disaster_rescue_v2-4` on the verified PDD split at `imgsz=960`, `epochs=40`, `batch=4`, `AdamW`, `lr0=0.0005`.
3. **Stage 2 — C2A Fine-Tuning (`v3_c2a_finetune_960-9`, Final Model)**: Fine-tuned from Stage 1 on C2A at `imgsz=960`, `epochs=30`, `patience=8`, `batch=4`, `AdamW`, `lr0=0.0001`, `lrf=0.1`, `close_mosaic=8`, `amp=True`, `seed=42` (`training/train_c2a.py`).
4. **Hard-Negative Exploration (Not Adopted)**: Subsequent 5-epoch hard-negative fine-tuning runs (`c2a_pdd_hn` and `c2a_hard_negative_v2`) were evaluated and documented in `evaluation/comparisons/hard_negative/` and `evaluation/comparisons/fp_comparison_20261125_095622/`; they did not improve precision/recall over `v3_c2a_finetune_960-9`, so `v3_c2a_finetune_960-9/weights/best.pt` remained the final selected model.

## 4. Overlapping Tiled Inference & Global NMS

To preserve small-object resolution without exceeding 6 GB laptop GPU VRAM:
- Images larger than `1.25 × tile_size` are partitioned into overlapping `512 × 512` crops with `20%` overlap (`stride = 410 px`), ensuring boundary coverage (`get_tile_positions` in `src/utilities/geometry.py`).
- Each tile is evaluated at `imgsz=960`, `conf=0.25`.
- Local tile boxes are mapped back to global image coordinates and merged via greedy confidence-sorted Non-Maximum Suppression (`IoU >= 0.50`, `global_nms_audited` in `src/tiled_inference/tiler.py`).
- Narrow boxes hugging tile borders (`height <= 12 px`, `aspect >= 3.5`, `edge_distance <= 8 px`) are flagged for operator review without automatic deletion.

## 5. Search-Priority Zone Scoring

Detections are aggregated onto a discrete `5 × 5` grid (`src/visualisation/priority_map.py`):
- Each bounding-box centre maps to cell `(row, col)`.
- Cell score (`0–100`):
  $$\text{Score} = 100 \times \left(0.70 \times \frac{\text{cell count}}{\max \text{cell count}} + 0.30 \times \text{mean confidence}\right)$$
- Priority bands: **HIGH** (`>= 75`), **MEDIUM** (`50–74.9`), **LOW** (`< 50`).
- **Important scope note**: This score is an explainable visual-attention aid based solely on detector outputs. It does **not** assess injury, entrapment, structural hazard, or medical urgency.
