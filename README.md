# Aerial Search and Rescue Assistant for Disaster Zones

> **Academic Research Prototype Disclaimer:** This software is an academic/research prototype for aerial person detection and visual search-area prioritisation. It is **not** a certified operational disaster-response, medical triage, or autonomous rescue-dispatch system. All detections and priority rankings require human verification.

---

## 1. Overview

The **Aerial Search and Rescue Assistant for Disaster Zones** is a Python and Ultralytics YOLO computer-vision system designed to help human reviewers locate small or distant people in aerial and drone imagery captured over post-disaster environments (collapsed buildings, floods, fires, and road incidents).

The project combines a **two-stage fine-tuned YOLO11n detector**, **512×512 overlapping tiled inference with global Non-Maximum Suppression (NMS)**, **explainable 5×5 spatial search-priority scoring**, and an **interactive Streamlit dashboard** supporting both image and video analysis.

---

## 2. Problem Statement

Aerial and UAV disaster imagery often captures people from high altitudes, where targets span fewer than 16×16 pixels after standard full-frame resizing (e.g., to 640×640 or 960×960). Standard generic detectors trained on ground-level datasets miss a high proportion of small, occluded, or top-down human figures in cluttered debris, water, or disaster scenes.

---

## 3. Objectives

- Detect people (`person` class) in aerial post-disaster imagery and drone footage.
- Compare a generic/baseline aerial person detector against a domain fine-tuned YOLO11n model.
- Improve small- and tiny-object recall on 6 GB consumer laptop GPUs using overlapping tiled inference (`512×512`, `20%` overlap) merged with global NMS.
- Evaluate detection quality rigorously using precision, recall, `mAP@0.5`, `mAP@0.5:0.95`, size-stratified recall (Tiny/Small/Medium/Large), false-positive/false-negative counts, and per-image latency.
- Generate visual detection overlays, Gaussian density heatmaps, and explainable 5×5 search-priority zone rankings.
- Provide an interactive Streamlit dashboard (`dashboard/dashboard.py`, launched via `app.py`) for inspecting full-image vs. tiled detections on images and videos.

---

## 4. Proposed Solution

1. **Domain Fine-Tuning**: Adapt a YOLO11n baseline through a verified Post-Disaster Dataset (PDD) split (`disaster_rescue_v3_finetune_960`) followed by 30-epoch fine-tuning on the C2A aerial disaster person dataset at `960×960` (`v3_c2a_finetune_960-9`, saved at `training/final_model/best.pt`).
2. **Overlapping Tiled Inference**: Partition images into `512×512` crops with `20%` overlap (`stride = 410 px`), run `960×960` inference per tile, map coordinates back to the original image frame, flag edge-strip artifacts for review, and deduplicate overlapping predictions via greedy global NMS (`IoU >= 0.50`).
3. **Explainable Search-Priority Grid**: Map detected person centres onto a `5×5` grid and score cells (`0–100`) using `70%` relative detection count and `30%` mean confidence, highlighting **HIGH** (`>=75`), **MEDIUM** (`50–74.9`), and **LOW** (`<50`) attention zones.

---

## 5. System Architecture

```mermaid
flowchart LR
    Input["Aerial Image / Drone Video"] --> Mode{"Inference Mode"}
    Mode -->|"Full Image (960x960)"| Detector["YOLO11n Detector<br/>(training/final_model/best.pt)"]
    Mode -->|"Tiled (512x512, 20% overlap)"| Tiler["Tile Slicer<br/>(src/tiled_inference/tiler.py)"]
    Tiler --> Detector
    Detector -->|"Per-tile boxes"| NMS["Global NMS & Edge-Strip Audit<br/>(IoU >= 0.50)"]
    Detector -->|"Full-frame boxes"| Viz["Overlays & 5x5 Priority Grid<br/>(src/visualisation/)"]
    NMS --> Viz
    Viz --> UI["Streamlit Dashboard & Exports<br/>(app.py -> dashboard/dashboard.py)"]
```

See [docs/architecture.md](docs/architecture.md) for the full module dependency diagram and dataflow walkthrough.

---

## 6. Technologies Used

| Component | Technology |
|---|---|
| Language & Runtime | Python `3.11.9` |
| Object Detection | Ultralytics YOLO (`YOLO11n`), PyTorch (`CUDA` / `CPU` fallback) |
| Image & Video Processing | OpenCV (`cv2`), Pillow (`PIL`) |
| Numerical & Tabular Analysis | NumPy, Pandas |
| Interactive Dashboard | Streamlit |
| Configuration | PyYAML (`configs/model_config.yaml`, `configs/c2a_dataset.yaml`) |
| Development Hardware | Windows 11, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), 24 GB RAM |

---

## 7. Dataset Description (Excluded from Repository)

Datasets are **not** included in this GitHub repository due to size and licensing constraints.

- **Post-Disaster Dataset (PDD) — Verified Split**: Used in Stage 1 fine-tuning (`713` train / `166` val images; `configs/verified_only_train.txt`, `configs/verified_only_val.txt`) after sequence-overlap and connected-component leakage auditing (`src/utilities/dataset_provenance_check.py`).
- **C2A Dataset (`C2A_Dataset/new_dataset3`)**: Used in Stage 2 fine-tuning and final benchmarking across disaster scenarios (`collapsed_building`, `fire`, `flood`, `traffic_incident`). Dataset structure verified by `evaluation/audit_summaries/c2a_audit_summary.txt`:
  - **Train**: `6,129` images, `215,821` `person` boxes
  - **Validation**: `2,043` images, `72,123` `person` boxes
  - **Test**: `2,043` images, `72,523` `person` boxes (`17,406` Tiny, `19,678` Small, `22,762` Medium, `12,677` Large)
  - **Total**: `10,215` images, `360,467` `person` annotations (single class `0: person`)

> **Note on disaster-object scope:** While the C2A imagery depicts collapsed buildings, floods, fires, and traffic incidents, the trained model and dataset labels define **only one object class (`person`)**. Structural damage and environmental hazards are not detected as separate bounding-box classes.

Configure local dataset paths in `configs/c2a_dataset.yaml` or via the `C2A_DATASET_DIR` environment variable.

---

## 8. Model and Training Methodology

- **Base Architecture**: Ultralytics `YOLO11n` (`5.55 MB` final weights at [`training/final_model/best.pt`](training/final_model/best.pt)).
- **Fine-Tuning Configuration (`training/train_c2a.py`, `training/configs/v3_c2a_finetune_960-9/args.yaml`)**:
  - Starting weights: Stage-1 PDD checkpoint (`disaster_rescue_v3_finetune_960/weights/best.pt`)
  - Input resolution: `imgsz=960`
  - Epochs: `30` (with `patience=8`, `close_mosaic=8`)
  - Batch size: `4` (tuned for 6 GB GPU VRAM)
  - Optimizer: `AdamW`, `lr0=0.0001`, `lrf=0.1`, `weight_decay=0.0005`, `warmup_epochs=1`
  - Precision / Reproducibility: `amp=True`, `deterministic=True`, `seed=42`

See [docs/methodology.md](docs/methodology.md) for full details on Stage 1, Stage 2, and hard-negative experiments.

---

## 9. Tiled Inference Explanation

Direct full-image inference scales an aerial frame down to `960×960`, compressing distant people to only a few pixels. Tiled inference (`src/tiled_inference/tiler.py`) instead:
1. Generates overlapping `512×512` crop coordinates (`20%` overlap, `stride=410 px`) using `get_tile_positions()`, adapting automatically if the image is near or below tile size (`<= 1.25 × tile_size`).
2. Runs `960×960` YOLO prediction on each crop (`conf=0.25`).
3. Translates tile-local coordinates back into full-image coordinates.
4. Flags narrow tile-edge boxes (`height <= 12 px`, `aspect >= 3.5`, `edge_distance <= 8 px`) as review-only candidates without deleting them.
5. Applies greedy confidence-sorted global NMS (`IoU >= 0.50`) across all tile candidates and logs every suppression decision.

---

## 10. Evaluation Methodology

Models and inference modes were evaluated using:
- **Ultralytics `val()` metrics**: Precision, Recall, `mAP@0.5`, and `mAP@0.5:0.95` on the C2A test split (`2,043` images).
- **Custom size-stratified evaluation (`src/evaluation/evaluate_tiled_test.py`)**: Greedy 1-to-1 IoU matching (`IoU >= 0.50`, `conf=0.25`) across normalized object scales (`Tiny <= 16 px`, `Small 16–32 px`, `Medium 32–64 px`, `Large > 64 px` at `960 px` scale).
- **Timing analysis (`scripts/analyze_timing.py`)**: Per-image latency (`mean`, `median`, `P95`) recorded from `evaluation/metrics/tiled_inference_512_test_per_image.csv`.

---

## 11. Experimental Results (Historical Recorded Benchmarks)

> All metrics below are **historical experimental measurements** recorded during development on the project workstation (Windows 11, RTX 4050 Laptop GPU 6 GB). Newly reproduced runs on different hardware may differ.

### Baseline vs. Fine-Tuned Model (C2A Test Split, `imgsz=960`)

Plots and confusion matrices are preserved in `evaluation/visualisations/baseline_on_c2a_test_960/` and `evaluation/visualisations/c2a_finetuned_test_960/`. (The summary table values below were recorded from console evaluation output during development; the external baseline checkpoint `person_baseline-3/weights/best.pt` is not bundled in GitHub.)

| Metric | Baseline (`person_baseline-3`) | Fine-Tuned (`v3_c2a_finetune_960-9`) |
|---|---:|---:|
| Precision | 47.22% | 82.31% |
| Recall | 20.16% | 71.70% |
| mAP@0.5 | 17.24% | 76.51% |
| mAP@0.5:0.95 | 7.10% | 48.46% |
| Inference time | 6.8 ms/image | 13.7 ms/image |

### Full-Image vs. 512×512 Tiled Inference (C2A Test Split)

Verified directly in [`evaluation/metrics/tiled_inference_512_test_comparison.csv`](evaluation/metrics/tiled_inference_512_test_comparison.csv) (`conf=0.25`, `IoU=0.50`, `tile_size=512×512`, `overlap=20%`):

| Metric | Full Image | Tiled (`512×512`) | Change |
|---|---:|---:|---:|
| Precision | 77.07% | 80.10% | +3.03 pp |
| Recall | 74.37% | 77.83% | +3.46 pp |
| True positives | 53,933 | 56,447 | +2,514 |
| False positives | 16,050 | 14,020 | -2,030 |
| False negatives | 18,590 | 16,076 | -2,514 |
| **Tiny-object recall (`<=16 px`)** | **54.00%** | **67.94%** | **+13.94 pp** |

### Inference-Speed Trade-Off

Verified in [`evaluation/metrics/tiled_inference_512_test_per_image.csv`](evaluation/metrics/tiled_inference_512_test_per_image.csv) via `python scripts/analyze_timing.py` (single recorded run; not a hardware-independent benchmark):

| Metric | Full Image | Tiled (`512×512`) |
|---|---:|---:|
| Average | 35.79 ms/image | 65.65 ms/image |
| Median | 22.56 ms/image | 34.38 ms/image |
| P95 | 53.44 ms/image | 161.10 ms/image |

Tiled inference adds **~83.4% average latency overhead (~1.83× slower)** because multiple overlapping crops are evaluated per image, in exchange for a **+13.94 percentage-point gain in tiny-object recall** and **2,030 fewer false positives** on the C2A test set.

### Training & Evaluation Visualisations

| Training Progress (`v3_c2a_finetune_960-9`) | Fine-Tuned Test PR Curve |
|---|---|
| ![Training Curves](evaluation/visualisations/v3_c2a_finetune_960-9/results.png) | ![Test PR Curve](evaluation/visualisations/c2a_finetuned_test_960/BoxPR_curve.png) |

| Sample Tiled Detection (`results/tiled_inference`) | Sample Priority Density Heatmap |
|---|---|
| ![Tiled Detection](assets/sample_results/tiled_inference/tiled_result.jpg) | ![Priority Heatmap](assets/sample_results/rescue_priority_heatmaps/collapsed_building_image0001_3_heatmap.jpg) |

---

## 12. Installation

### Prerequisites
- Python **3.11.9** (recommended)
- NVIDIA GPU with CUDA support recommended for real-time/video processing; **CPU fallback is supported** in the dashboard and CLI (`--device cpu`).

### Setup (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd Aerial_Disaster_Rescue_AI_GitHub

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(For GPU acceleration, install the CUDA-enabled PyTorch wheel matching your CUDA driver from pytorch.org if `pip install -r requirements.txt` installs a CPU-only torch wheel.)*

---

## 13. Usage

### Launch the Interactive Streamlit Dashboard

```powershell
streamlit run app.py
```
*(Or `streamlit run dashboard/dashboard.py`)*

Dashboard features include:
- **Image Mode**: Upload aerial images; run `Full image`, `512 tiled`, or `Compare both`; inspect tile coordinates, raw pre-NMS candidates, edge-strip review flags, global NMS suppression audit, optional `512 vs 640` tile comparison and `640 / 960 / 1280` scale sweep, `5×5` search-priority map, and download PNG/CSV outputs.
- **Video Mode**: Upload MP4/MOV/AVI/MKV drone footage; run frame-by-frame `Full frame`, tiled, or `Compare both`; view priority-coloured bounding boxes, top-right cumulative priority HUD, clip-wide zone rankings, and download annotated MP4 and CSV metrics.

### Run CLI Inference on a Sample Image

```powershell
python scripts/run_inference.py --image assets/sample_results/visual_test_samples/collapsed_building_image0241_0.jpg --device cpu
```

### Generate Rescue Priority Heatmaps

```powershell
python scripts/generate_rescue_priority_heatmap.py --image assets/sample_results/visual_test_samples/flood_image0274_3.jpg --device cpu
```

### Reproduce Timing Summary from Saved Evaluation CSV

```powershell
python scripts/analyze_timing.py
```

### Configure Dataset & Run Fine-Tuning (Requires Local C2A Dataset)

1. Edit `configs/c2a_dataset.yaml` (or set `$env:C2A_DATASET_DIR = "path/to/C2A_Dataset/new_dataset3"`).
2. Run:
   ```powershell
   python training/train_c2a.py --data configs/c2a_dataset.yaml --base-model <path-to-stage1-best.pt>
   ```

---

## 14. Project Structure

See [docs/project_structure.md](docs/project_structure.md) for the complete annotated folder tree, and [docs/experiments.md](docs/experiments.md) / [docs/methodology.md](docs/methodology.md) for detailed technical documentation.

---

## 15. Limitations

- **Single-class detector (`person` only)**: Does not detect collapsed buildings, fire, floodwater, or hazards as separate bounding-box classes.
- **No survivor/medical assessment**: Detects person-like visual appearances only; cannot determine whether a person is alive, injured, trapped, or in distress.
- **No GPS / georeferencing**: Operates in pixel coordinates; does not convert detections into geographic coordinates.
- **Video mode aggregates observations, not tracked IDs**: The same stationary person appearing across multiple frames contributes multiple observations to cumulative zone counts.
- **Speed vs. recall trade-off**: Tiled inference increases latency (~1.83× on average in recorded tests) and can occasionally reduce recall on large targets split across tiles.
- **Counts are not recall**: On unlabelled uploaded images, higher detection counts do not prove higher true-positive recall without ground-truth annotations.

---

## 16. Future Improvements

- Multi-object tracking (e.g., ByteTrack / BoT-SORT) in video mode for unique person counting rather than frame-observation aggregation.
- Multi-class disaster-context detection (collapsed structures, flooded roads, safe landing zones) when annotated multi-class aerial datasets are incorporated.
- Optional camera telemetry / GPS footprint projection for approximate geo-tagging.
- Batched tile inference or TensorRT/ONNX export to reduce tiled inference P95 latency on edge/UAV hardware.

---

## 17. Academic & Research Context

Developed as an academic AI/ML computer-vision research project investigating domain adaptation and overlapping tiled inference for small-object human detection in aerial disaster imagery.

---

## 18. Author & Contributions

- **Author / Maintainer**: Pradeep (Project owner — model training, C2A dataset auditing, tiled inference evaluation, rescue-priority analysis, and dashboard development).
- Contributions, issue reports, and academic reproducibility extensions are welcome via pull requests.

---

## License

This project is released under the terms specified in [LICENSE](LICENSE) (MIT License).
