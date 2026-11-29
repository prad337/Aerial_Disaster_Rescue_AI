# Project Structure

```text
Aerial_Disaster_Rescue_AI_GitHub/
├── README.md                               # Main project documentation
├── requirements.txt                        # Core Python dependencies
├── .gitignore                              # Excludes datasets, venvs, caches, and oversized dumps
├── LICENSE                                 # MIT License
├── app.py                                  # Root launcher for `streamlit run app.py`
│
├── configs/
│   ├── model_config.yaml                   # Model, tiling, NMS, and 5x5 priority-grid defaults
│   ├── c2a_dataset.yaml                    # Configurable C2A dataset YAML template
│   ├── pdd_dataset.yaml                    # Configurable PDD verified-split YAML template
│   ├── verified_only_train.txt             # Verified PDD training image list (713 images)
│   └── verified_only_val.txt               # Verified PDD validation image list (166 images)
│
├── src/
│   ├── __init__.py
│   ├── detection/
│   │   ├── __init__.py
│   │   └── detector.py                     # YOLO checkpoint loading, warmup, and crop inference
│   ├── inference/
│   │   ├── __init__.py
│   │   └── full_inference.py               # Full-image inference and 640/960/1280 scale sweep
│   ├── tiled_inference/
│   │   ├── __init__.py
│   │   └── tiler.py                        # Overlapping tiling, global NMS audit, edge-strip flagging
│   ├── visualisation/
│   │   ├── __init__.py
│   │   ├── overlay.py                      # Bounding-box and pre-NMS candidate overlays
│   │   └── priority_map.py                 # 5x5 search-priority ranking, grid map, and video HUD
│   ├── evaluation/                         # Preserved evaluation, recall, SAHI, and FP comparison scripts
│   └── utilities/                          # Path/config helpers, geometry helpers, and dataset audit tools
│
├── dashboard/
│   ├── dashboard.py                        # Main Streamlit dashboard (Image + Video modes)
│   └── legacy_aerosar_app.py               # Earlier image-only AEROSAR Streamlit prototype
│
├── training/
│   ├── train_c2a.py                        # Configurable C2A fine-tuning script
│   ├── final_model/
│   │   └── best.pt                         # Final C2A fine-tuned YOLO11n weights (5.55 MB)
│   ├── configs/                            # Training args.yaml, results.csv, and run_manifest.json
│   └── legacy_scripts/                     # Historical training, hard-negative, and test scripts
│
├── evaluation/
│   ├── metrics/                            # Test/val CSVs, timing CSV, small-person recall CSVs
│   ├── comparisons/                        # Baseline vs fine-tuned, SAHI, tiled, hard-negative, FP CSVs
│   ├── csv/                                # Confidence/NMS sweep counts
│   ├── visualisations/                     # PR/F1/P/R curves, confusion matrices, training plots
│   └── audit_summaries/                    # Dataset audit & provenance reports (txt, json, csv)
│
├── scripts/
│   ├── run_inference.py                    # CLI demo for full-image, tiled, and priority-grid output
│   ├── analyze_timing.py                   # Computes avg/median/P95 timing from test CSV
│   └── generate_rescue_priority_heatmap.py # Generates detection, Gaussian heatmap, and grid images
│
├── assets/
│   ├── sample_results/                     # Sample test images, heatmaps, overlays, tiled outputs
│   ├── screenshots/                        # Placeholder for UI screenshots
│   └── diagrams/                           # Placeholder for diagrams
│
├── docs/
│   ├── architecture.md                     # Architecture overview and Mermaid module diagram
│   ├── methodology.md                      # Dataset lineage, two-stage fine-tuning, tiling, priority score
│   ├── experiments.md                      # Historical benchmarks and speed/accuracy analysis
│   ├── project_structure.md                # This folder overview
│   └── PHASE2_COMPLETION_README.txt        # Historical Phase 2 verified-split documentation
│
└── archive/
    ├── README.md                           # Guide to items excluded from GitHub & stored in archive ZIP
    └── ARCHIVE_CONTENTS.md                 # Complete inventory of included/excluded archive items
```
