# System Architecture

This document describes the architecture and module relationships of the **Aerial Search and Rescue Assistant for Disaster Zones**.

## End-to-End Pipeline

1. **Configuration & Model Resolution (`configs/`, `src/utilities/config.py`)**
   - Loads inference, tiling (`512x512`, `20%` overlap), NMS (`0.50`), and 5×5 priority-grid parameters from `configs/model_config.yaml`.
   - Resolves the fine-tuned YOLO11n checkpoint (`training/final_model/best.pt`, overridable via `AEROSAR_MODEL_PATH`) and optional external dataset/baseline paths (`C2A_DATASET_DIR`, `PDD_DATASET_DIR`, `AEROSAR_BASELINE_MODEL_PATH`).
2. **Detection Core (`src/detection/detector.py`)**
   - Loads and caches the Ultralytics YOLO checkpoint (`load_yolo_model`), handles CUDA/CPU device warmup (`warmup_model`), and executes single-frame or single-crop prediction (`predict_crop`).
3. **Inference Modes (`src/inference/`, `src/tiled_inference/`)**
   - **Full-Image Inference (`full_inference.py`)**: Runs a single `960x960` pass on the input image/frame (`infer_full`) or sweeps across `640`, `960`, and `1280` resolutions (`run_scale_sweep`).
   - **Tiled Inference (`tiler.py`)**: Splits the image into overlapping `512x512` crops using adaptive grid coordinates (`get_tile_positions`), transforms local detections back to global coordinates, flags edge-strip artifacts for human review (`is_suspicious_edge_strip`), and merges overlapping boxes across tile boundaries with greedy NMS (`global_nms_audited`).
4. **Visualisation & Search-Priority Scoring (`src/visualisation/`)**
   - **`overlay.py`**: Renders green detection boxes (`draw_detections`) and raw pre-NMS candidate diagnostics (`draw_candidate_review`).
   - **`priority_map.py`**: Maps bounding-box centres onto a `5x5` spatial grid, computes the operator-assistance priority score:
     $$\text{Score} = 100 \times \left(0.70 \times \frac{\text{cell detections}}{\max \text{cell detections}} + 0.30 \times \text{mean confidence}\right)$$
     and renders both image-level grid heatmaps (`draw_priority_grid`) and frame-by-frame cumulative video HUDs (`draw_video_person_priority_labels`, `draw_video_priority_overlay`).
5. **Interactive Dashboard & CLI (`app.py`, `dashboard/dashboard.py`, `scripts/`)**
   - `app.py` launches `dashboard/dashboard.py` under Streamlit for interactive **Image** and **Video** inspection, diagnostics, and CSV/PNG/MP4 export.
   - `scripts/run_inference.py` and `scripts/generate_rescue_priority_heatmap.py` provide headless CLI execution on single images.

## Module Dependency Diagram

```mermaid
flowchart TD
    User(["User / Operator"]) --> App["app.py (Launcher)"]
    User --> CLI["scripts/run_inference.py"]
    App --> Dash["dashboard/dashboard.py (Streamlit UI)"]

    Config["configs/model_config.yaml<br/>configs/c2a_dataset.yaml"] --> CfgLoader["src/utilities/config.py"]
    ModelPt["training/final_model/best.pt<br/>(YOLO11n C2A Fine-Tuned)"] --> Detector["src/detection/detector.py"]

    Dash --> CfgLoader
    Dash --> Detector
    Dash --> FullInf["src/inference/full_inference.py"]
    Dash --> TiledInf["src/tiled_inference/tiler.py"]
    Dash --> Overlay["src/visualisation/overlay.py"]
    Dash --> Priority["src/visualisation/priority_map.py"]

    CLI --> CfgLoader
    CLI --> Detector
    CLI --> FullInf
    CLI --> TiledInf
    CLI --> Overlay
    CLI --> Priority

    FullInf --> Detector
    FullInf --> Overlay
    TiledInf --> Detector
    TiledInf --> Geom["src/utilities/geometry.py"]
    TiledInf --> Overlay
    Priority --> Geom

    Train["training/train_c2a.py"] --> Config
    Train --> ModelPt
    Eval["src/evaluation/*"] --> CfgLoader
    Eval --> Metrics["evaluation/metrics/<br/>evaluation/comparisons/"]
    Timing["scripts/analyze_timing.py"] --> Metrics
```
