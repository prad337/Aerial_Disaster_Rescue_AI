"""Aerial Search & Rescue Assistant — Interactive Streamlit Dashboard."""

from pathlib import Path
import io
import math
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.detector import load_yolo_model, warmup_model
from src.inference.full_inference import infer_full, run_scale_sweep
from src.tiled_inference.tiler import infer_tiled, run_tile_size_comparison
from src.utilities.config import load_model_config, resolve_model_path
from src.utilities.geometry import clamp
from src.visualisation.overlay import draw_candidate_review, draw_detections
from src.visualisation.priority_map import (
    build_search_priority,
    build_video_search_priority,
    draw_priority_grid,
    draw_video_person_priority_labels,
    draw_video_priority_overlay,
)


# ============================================================
# CONFIGURATION
# ============================================================

_CFG = load_model_config()
_MODEL_CFG = _CFG.get("model", {})
_TILING_CFG = _CFG.get("tiling", {})
_GRID_CFG = _CFG.get("priority_grid", {})

MODEL_PATH = resolve_model_path()
MODEL_IMGSZ = int(_MODEL_CFG.get("imgsz", 960))
TILE_SIZE_DEFAULT = int(_TILING_CFG.get("tile_size", 512))
TILE_OVERLAP_DEFAULT = float(_TILING_CFG.get("overlap", 0.20))
GRID_N = int(_GRID_CFG.get("grid_size", 5))

VIDEO_RENDER_VERSION = "priority_colours_v3"

st.set_page_config(
    page_title="Aerial Search & Rescue Assistant",
    page_icon="🛟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {
    padding-top: 1.25rem;
    padding-bottom: 1.8rem;
    max-width: 1500px;
}
h1 {letter-spacing: -0.025em;}
div[data-testid="stMetric"] {
    background: rgba(120,130,150,.08);
    border: 1px solid rgba(120,130,150,.18);
    padding: 12px 14px;
    border-radius: 12px;
}
div[data-testid="stMetricLabel"] {font-size: .88rem;}
div[data-testid="stMetricValue"] {font-size: 1.65rem;}
div[data-testid="stSidebar"] {min-width: 310px;}
.small-note {font-size: .86rem; opacity: .82;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model(path_str: str):
    """Load and cache the YOLO detector checkpoint."""
    return load_yolo_model(path_str)


def process_video(
    video_bytes,
    filename,
    model,
    conf,
    device,
    inference_mode,
    tile_size=512,
    overlap=0.20,
    max_frames=300,
    progress=None,
):
    """Run frame-by-frame person detection and cumulative zone ranking on an uploaded video."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for video mode. "
            "Install it using: python -m pip install opencv-python"
        ) from exc

    suffix = Path(filename).suffix.lower() or ".mp4"

    with tempfile.TemporaryDirectory(prefix="aerial_video_") as temp_dir:
        input_path = os.path.join(temp_dir, "input" + suffix)
        output_path = os.path.join(temp_dir, "annotated_output.mp4")

        with open(input_path, "wb") as f:
            f.write(video_bytes)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise RuntimeError(
                "Could not open this video. Try an MP4 (H.264) or AVI file."
            )

        source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = 25.0

        source_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if width <= 0 or height <= 0:
            cap.release()
            raise RuntimeError("Could not read the video's frame dimensions.")

        target_frames = (
            source_total if max_frames == 0 else min(source_total, max_frames)
        )
        if target_frames <= 0:
            target_frames = max_frames if max_frames > 0 else 1

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, source_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create the annotated MP4 output.")

        rows = []
        zone_stats = {
            (r, c): {"confidences": [], "frames": set(), "first": None, "last": None}
            for r in range(GRID_N)
            for c in range(GRID_N)
        }

        frame_index = 0
        total_inference_time = 0.0

        try:
            while True:
                if max_frames > 0 and frame_index >= max_frames:
                    break

                ok, frame_bgr = cap.read()
                if not ok:
                    break

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)

                if inference_mode == "Full frame":
                    dets, elapsed, n_tiles = infer_full(
                        model, frame_pil, conf, device, imgsz=MODEL_IMGSZ
                    )
                else:
                    dets, elapsed, n_tiles, _ = infer_tiled(
                        model, frame_pil, conf, device, tile_size, overlap, imgsz=MODEL_IMGSZ
                    )

                timestamp = frame_index / source_fps

                for det in dets:
                    cx = (det[0] + det[2]) / 2.0
                    cy = (det[1] + det[3]) / 2.0
                    col = clamp(int(cx / max(width, 1) * GRID_N), 0, GRID_N - 1)
                    row = clamp(int(cy / max(height, 1) * GRID_N), 0, GRID_N - 1)

                    stats = zone_stats[(row, col)]
                    stats["confidences"].append(float(det[4]))
                    stats["frames"].add(frame_index + 1)
                    if stats["first"] is None:
                        stats["first"] = timestamp
                    stats["last"] = timestamp

                current_priority = build_video_search_priority(zone_stats, n=GRID_N)
                annotated = draw_video_person_priority_labels(
                    frame_pil, dets, current_priority, grid_n=GRID_N
                )
                annotated = draw_video_priority_overlay(
                    annotated, current_priority, timestamp
                )
                annotated_bgr = cv2.cvtColor(np.asarray(annotated), cv2.COLOR_RGB2BGR)
                writer.write(annotated_bgr)

                total_inference_time += elapsed
                rows.append(
                    {
                        "Frame": frame_index + 1,
                        "Timestamp (s)": round(timestamp, 3),
                        "Persons detected": len(dets),
                        "Inference time (s)": round(elapsed, 4),
                        "Inference FPS": round(1.0 / elapsed, 3) if elapsed > 0 else np.nan,
                        "Tiles processed": n_tiles,
                        "Mean confidence": (
                            round(float(np.mean([d[4] for d in dets])), 4) if dets else np.nan
                        ),
                    }
                )

                frame_index += 1
                if progress is not None:
                    progress(min(frame_index / max(target_frames, 1), 1.0))

        finally:
            cap.release()
            writer.release()

        if frame_index == 0 or not os.path.isfile(output_path):
            raise RuntimeError("No video frames could be processed.")

        with open(output_path, "rb") as f:
            output_bytes = f.read()

    metrics = pd.DataFrame(rows)
    summary = {
        "frames_processed": frame_index,
        "source_frames": source_total,
        "source_fps": source_fps,
        "width": width,
        "height": height,
        "duration_processed": frame_index / source_fps,
        "average_detections": float(metrics["Persons detected"].mean()),
        "maximum_detections": int(metrics["Persons detected"].max()),
        "total_detections_across_frames": int(metrics["Persons detected"].sum()),
        "average_inference_fps": (
            frame_index / total_inference_time if total_inference_time > 0 else 0.0
        ),
        "average_inference_time": total_inference_time / frame_index,
    }
    video_priority = build_video_search_priority(zone_stats, n=GRID_N)
    return output_bytes, metrics, summary, video_priority


def image_png_bytes(img: Image.Image) -> bytes:
    """Serialize a PIL image to PNG bytes for download."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_metrics(dets, elapsed: float, n_tiles: int) -> None:
    """Render standard four-column detection KPIs."""
    cols = st.columns(4)
    cols[0].metric("Persons detected", len(dets))
    cols[1].metric("Inference time", f"{elapsed:.2f} s")
    cols[2].metric("Tiles processed", n_tiles)
    cols[3].metric(
        "Mean confidence",
        f"{np.mean([d[4] for d in dets]):.2f}" if dets else "—",
    )


def resolve_compute_device(selected_device: str) -> str:
    """Fall back to CPU gracefully when CUDA is selected but unavailable."""
    if selected_device == "0":
        try:
            import torch

            if not torch.cuda.is_available():
                st.warning("CUDA is not available; switching to CPU.")
                return "cpu"
        except Exception:
            return "cpu"
    return selected_device


# ============================================================
# HEADER
# ============================================================

st.title("🛟 Aerial Search & Rescue Assistant")
st.caption(
    "AI-assisted aerial person detection with "
    "explainable search-priority zone ranking."
)
st.markdown("""
This prototype detects people in aerial disaster imagery.
**Tiled inference** analyzes smaller crops to improve visibility
of small targets.

The search-priority score ranks image regions using
detected-person count and mean detector confidence.

It is an operator-assistance ranking only—not a medical triage,
survivor-status, hazard, or verified rescue-urgency assessment.
""")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("Input and inference settings")

    input_type = st.radio("Input type", ["Image", "Video"], index=0, horizontal=True)
    conf = st.slider("Confidence threshold", 0.05, 0.80, 0.25, 0.05)
    device_choice = st.radio("Device", ["GPU (CUDA)", "CPU"], index=0)
    device = "0" if device_choice.startswith("GPU") else "cpu"

    if input_type == "Image":
        mode = st.radio(
            "Analysis mode",
            ["Compare both", "Full image", "512 tiled"],
            index=0,
        )
        tile_size = st.selectbox("Tile size", [512], index=0)
        overlap = st.slider("Tile overlap", 0.0, 0.40, TILE_OVERLAP_DEFAULT, 0.05)
        show_boxes_on_grid = st.checkbox(
            "Show detection boxes on priority grid", value=False
        )
        show_conf_labels = st.checkbox(
            "Show confidence labels on detections", value=True
        )
        show_diagnostics = st.checkbox("Show inference diagnostics", value=True)
        run_scale_sweep_toggle = st.checkbox(
            "Run full-image 640 / 960 / 1280 scale sweep", value=False
        )
        run_tile_compare_toggle = st.checkbox(
            "Compare 512 vs 640 tile sizes (recommended diagnostic)", value=True
        )
    else:
        video_tile_size = st.selectbox("Video tile size", [512, 640], index=0)
        video_tiled_label = f"{video_tile_size} tiled"
        video_mode = st.radio(
            "Video inference",
            ["Full frame", video_tiled_label, "Compare both"],
            index=2,
        )
        video_overlap = st.slider(
            "Video tile overlap", 0.0, 0.40, TILE_OVERLAP_DEFAULT, 0.05
        )
        max_video_frames = st.number_input(
            "Maximum frames to process (0 = entire video)",
            min_value=0,
            max_value=100000,
            value=300,
            step=100,
            help=(
                "Start with 300 frames for a quick test. "
                "Set 0 to process the complete footage."
            ),
        )

    st.divider()
    st.caption("Model: YOLO11n fine-tuned on C2A person dataset")
    st.caption(f"Checkpoint: `{MODEL_PATH.relative_to(ROOT) if MODEL_PATH.is_relative_to(ROOT) else MODEL_PATH.name}`")


if not MODEL_PATH.is_file():
    st.error(f"Model checkpoint not found:\n`{MODEL_PATH}`")
    st.info(
        "Confirm `training/final_model/best.pt` exists or set `AEROSAR_MODEL_PATH`."
    )
    st.stop()


# ============================================================
# VIDEO INPUT AND ANALYSIS
# ============================================================

if input_type == "Video":
    st.subheader("Drone footage person detection")
    st.caption(
        "Upload drone footage to run the existing C2A-trained "
        "model frame by frame. Each detected person receives "
        "a priority label containing the zone rank, grid cell, "
        "priority band and detection confidence. A compact "
        "cumulative priority summary is also displayed in the "
        "top-right corner of each frame."
    )

    uploaded_video = st.file_uploader(
        "Upload drone video",
        type=["mp4", "mov", "avi", "mkv", "mpeg", "mpg"],
        key="drone_video_upload",
    )

    if uploaded_video is None:
        st.info(
            "Upload your drone footage. Start with a short clip; "
            "you can process the full video by setting the frame limit to 0."
        )
        st.stop()

    video_signature = (
        VIDEO_RENDER_VERSION,
        uploaded_video.name,
        uploaded_video.size,
        conf,
        device,
        video_mode,
        video_tile_size,
        video_overlap,
        int(max_video_frames),
    )

    st.write(
        f"**Video:** `{uploaded_video.name}` · "
        f"{uploaded_video.size / (1024 * 1024):.1f} MB"
    )
    st.info(
        f"Mode: {video_mode} · Confidence: {conf:.2f} · "
        f"Frame limit: {'entire video' if int(max_video_frames) == 0 else int(max_video_frames)}"
    )

    if st.button("🚀 Analyse drone video", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading model and warming up the selected device…"):
                model = load_model(str(MODEL_PATH))
                device = resolve_compute_device(device)
                warmup_model(model, device, imgsz=MODEL_IMGSZ)

            methods = (
                ["Full frame", video_tiled_label]
                if video_mode == "Compare both"
                else [video_mode]
            )
            video_results = {}

            for method in methods:
                st.markdown(f"#### Processing: {method}")
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def update_progress(value, label=status_text, bar=progress_bar):
                    label.caption(f"Processing frames… {value * 100:.1f}%")
                    bar.progress(value)

                output_bytes, frame_metrics, summary, video_priority = process_video(
                    uploaded_video.getvalue(),
                    uploaded_video.name,
                    model,
                    conf,
                    device,
                    method,
                    video_tile_size,
                    video_overlap,
                    int(max_video_frames),
                    update_progress,
                )

                video_results[method] = {
                    "video": output_bytes,
                    "metrics": frame_metrics,
                    "summary": summary,
                    "priority": video_priority,
                }
                status_text.success(f"Finished {summary['frames_processed']} frames.")

            st.session_state["video_results"] = video_results
            st.session_state["video_signature"] = video_signature

        except Exception as e:
            st.error(f"Video analysis failed: {e}")
            st.stop()

    saved_video_results = st.session_state.get("video_results")
    if saved_video_results and st.session_state.get("video_signature") == video_signature:
        st.subheader("Video analysis results")

        for method, item in saved_video_results.items():
            summary = item["summary"]
            priority_df = item["priority"]

            st.markdown(f"### {method}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Frames processed", f"{summary['frames_processed']:,}")
            m2.metric("Average detections / frame", f"{summary['average_detections']:.1f}")
            m3.metric("Average inference FPS", f"{summary['average_inference_fps']:.2f}")
            m4.metric("Max detections in a frame", f"{summary['maximum_detections']}")

            st.caption(
                f"Source: {summary['width']}×{summary['height']} · "
                f"{summary['source_fps']:.2f} FPS · "
                f"Processed duration: {summary['duration_processed']:.1f}s · "
                f"Average inference time: {summary['average_inference_time']:.3f}s/frame"
            )

            st.markdown("#### 🎥 Analysed drone video")
            st.video(item["video"])
            st.caption(
                "Each bounding box displays the person's zone priority rank, grid cell, "
                "priority band and detection confidence. The top-right HUD shows the "
                "three highest-ranked zones at that point in the video."
            )
            st.markdown("""
            **Priority label colours:**

            - 🔴 HIGH — highest priority band
            - 🟡 MEDIUM — medium priority band
            - 🔵 LOW — lower priority band
            - ⚪ GREY — zone not ranked
            """)

            st.download_button(
                f"Download {method} annotated video",
                data=item["video"],
                file_name=f"{Path(uploaded_video.name).stem}_{method.lower().replace(' ', '_')}_annotated.mp4",
                mime="video/mp4",
                key=f"download_video_{method.replace(' ', '_')}",
            )

            st.divider()
            st.markdown("#### 🛟 Rescue search-priority ranking")
            st.caption(
                "This final ranking is calculated from detection observations across the "
                "processed video. It is a cumulative zone-level ranking, not individual-person rescue triage."
            )

            if priority_df.empty:
                st.info("No person detections were found. There are no search zones to rank.")
            else:
                top_items = priority_df.head(3)
                rank_cols = st.columns(3)
                for i, (_, zone_row) in enumerate(top_items.iterrows()):
                    band = zone_row["Priority band"]
                    rank_cols[i].metric(
                        f"Priority #{int(zone_row['Rank'])}",
                        f"{zone_row['Search priority score (0-100)']:.1f}/100",
                        f"R{int(zone_row['Row'])} C{int(zone_row['Column'])} · {band}",
                    )

                st.markdown("**Complete clip-wide priority ranking**")
                display_df = priority_df[
                    [
                        "Rank",
                        "Grid cell",
                        "Detection observations",
                        "Frames with detections",
                        "Mean confidence",
                        "Search priority score (0-100)",
                        "Priority band",
                        "First detected (s)",
                        "Last detected (s)",
                    ]
                ].copy()

                st.dataframe(
                    display_df.style.format(
                        {
                            "Mean confidence": "{:.3f}",
                            "Search priority score (0-100)": "{:.1f}",
                            "First detected (s)": "{:.1f}",
                            "Last detected (s)": "{:.1f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    f"Download {method} priority ranking CSV",
                    data=priority_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"{Path(uploaded_video.name).stem}_{method.lower().replace(' ', '_')}_priority_ranking.csv",
                    mime="text/csv",
                    key=f"priority_csv_{method.replace(' ', '_')}",
                )

            st.divider()
            st.markdown("**Per-frame detection metrics**")
            st.dataframe(item["metrics"], use_container_width=True, hide_index=True)
            st.download_button(
                f"Download {method} frame metrics CSV",
                data=item["metrics"].to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(uploaded_video.name).stem}_{method.lower().replace(' ', '_')}_frame_metrics.csv",
                mime="text/csv",
                key=f"download_csv_{method.replace(' ', '_')}",
            )

        if len(saved_video_results) == 2:
            st.subheader("Full-frame vs tiled comparison")
            full_metrics = saved_video_results["Full frame"]["metrics"]
            tiled_metrics = saved_video_results[video_tiled_label]["metrics"]

            compare = full_metrics[
                ["Frame", "Timestamp (s)", "Persons detected", "Inference time (s)"]
            ].merge(
                tiled_metrics[["Frame", "Persons detected", "Inference time (s)"]],
                on="Frame",
                suffixes=(" - Full", " - Tiled"),
            ).rename(
                columns={
                    "Persons detected - Full": "Detections - Full frame",
                    "Persons detected - Tiled": f"Detections - {video_tiled_label}",
                    "Inference time (s) - Full": "Time - Full (s)",
                    "Inference time (s) - Tiled": f"Time - {video_tiled_label} (s)",
                }
            )
            st.dataframe(compare, use_container_width=True, hide_index=True)
            st.download_button(
                "Download full vs tiled comparison CSV",
                data=compare.to_csv(index=False).encode("utf-8"),
                file_name="video_full_vs_tiled_comparison.csv",
                mime="text/csv",
            )
    elif saved_video_results:
        st.warning(
            "The video or settings changed. Click **Analyse drone video** to generate updated results."
        )

    st.stop()


# ============================================================
# IMAGE SELECTION
# ============================================================

uploaded = st.file_uploader(
    "Upload a disaster/aerial image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded is None:
    st.info(
        "Upload an image to start. For the presentation, "
        "choose a genuine aerial image with visible small people."
    )
    st.stop()

try:
    original = Image.open(uploaded).convert("RGB")
    original.load()
except Exception as e:
    st.error(f"Could not open this image: {e}")
    st.stop()

upload_signature = (uploaded.name, uploaded.size)
if st.session_state.get("upload_signature") != upload_signature:
    st.session_state["upload_signature"] = upload_signature
    st.session_state.pop("inference_results", None)

st.markdown(f"**Image:** `{uploaded.name}` · {original.width} × {original.height} px")

max_display_width = 1150
preview = original.copy()
if preview.width > max_display_width:
    nh = int(preview.height * max_display_width / preview.width)
    preview = preview.resize((max_display_width, nh), Image.Resampling.LANCZOS)


# ============================================================
# RUN IMAGE ANALYSIS
# ============================================================

if st.button("🚀 Run analysis", type="primary", use_container_width=True):
    try:
        with st.spinner("Loading model and running inference…"):
            model = load_model(str(MODEL_PATH))
            device = resolve_compute_device(device)
            warmup_model(model, device, imgsz=MODEL_IMGSZ)

            results = {}

            if mode in ("Compare both", "Full image"):
                full, full_t, full_tiles = infer_full(
                    model, original, conf, device, imgsz=MODEL_IMGSZ
                )
                results["full"] = {"dets": full, "elapsed": full_t, "tiles": full_tiles}

            if mode in ("Compare both", "512 tiled"):
                tiled, tiled_t, tiled_tiles, tiled_diag = infer_tiled(
                    model, original, conf, device, tile_size, overlap, imgsz=MODEL_IMGSZ
                )
                results["tiled"] = {
                    "dets": tiled,
                    "elapsed": tiled_t,
                    "tiles": tiled_tiles,
                    "diagnostics": tiled_diag,
                }

            if run_scale_sweep_toggle:
                with st.spinner(
                    "Running 640 / 960 / 1280 scale sweep (warm-up + two timed runs each)…"
                ):
                    sweep_df, sweep_images = run_scale_sweep(model, original, conf, device)
                results["scale_sweep"] = {"table": sweep_df, "images": sweep_images}

            if run_tile_compare_toggle:
                with st.spinner("Comparing 512 and 640 tiled inference…"):
                    tile_compare_df, tile_compare_images = run_tile_size_comparison(
                        model, original, conf, device, overlap, imgsz=MODEL_IMGSZ
                    )
                results["tile_compare"] = {
                    "table": tile_compare_df,
                    "images": tile_compare_images,
                }

            results["run_signature"] = (
                mode,
                conf,
                tile_size,
                overlap,
                device,
                run_scale_sweep_toggle,
                run_tile_compare_toggle,
            )
            st.session_state["inference_results"] = results

    except Exception as e:
        st.error(f"Inference failed: {e}")
        if device == "0":
            st.warning(
                "If CUDA ran out of memory, retry with CPU. "
                "GPU inference may also fail if CUDA isn't available."
            )
        st.stop()


results = st.session_state.get("inference_results")
expected_signature = (
    mode,
    conf,
    tile_size,
    overlap,
    device,
    run_scale_sweep_toggle,
    run_tile_compare_toggle,
)

if results and results.get("run_signature") != expected_signature:
    st.warning("Settings changed since the last run. Click **Run analysis** to refresh results.")
    results = None

if not results:
    st.image(preview, caption="Uploaded image", use_container_width=True)
    st.stop()


# ============================================================
# IMAGE DETECTION RESULTS
# ============================================================

st.subheader("Detection results")

if "full" in results and "tiled" in results:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Full-image inference")
        full = results["full"]
        st.image(
            draw_detections(original, full["dets"], show_conf_labels),
            use_container_width=True,
        )
        render_metrics(full["dets"], full["elapsed"], full["tiles"])

    with c2:
        st.markdown(f"### {tile_size}×{tile_size} tiled inference")
        tiled = results["tiled"]
        st.image(
            draw_detections(original, tiled["dets"], show_conf_labels),
            use_container_width=True,
        )
        render_metrics(tiled["dets"], tiled["elapsed"], tiled["tiles"])

    st.caption(
        "Per-image counts are not recall: without ground-truth boxes for this "
        "uploaded image, a larger count does not necessarily mean better detection."
    )
elif "full" in results:
    st.markdown("### Full-image inference")
    full = results["full"]
    st.image(
        draw_detections(original, full["dets"], show_conf_labels),
        use_container_width=True,
    )
    render_metrics(full["dets"], full["elapsed"], full["tiles"])
else:
    st.markdown(f"### {tile_size}×{tile_size} tiled inference")
    tiled = results["tiled"]
    st.image(
        draw_detections(original, tiled["dets"], show_conf_labels),
        use_container_width=True,
    )
    render_metrics(tiled["dets"], tiled["elapsed"], tiled["tiles"])


# ============================================================
# INFERENCE DIAGNOSTICS
# ============================================================

if show_diagnostics and "tiled" in results and results["tiled"].get("diagnostics"):
    diag = results["tiled"]["diagnostics"]
    with st.expander("Inference diagnostics", expanded=False):
        st.write("**Tile start coordinates**")
        st.write(f"X: {diag['tile_starts_x']} · Y: {diag['tile_starts_y']}")
        st.write(f"Detections before global NMS: **{diag['detections_before_global_nms']}**")
        st.write(f"Detections after global NMS: **{diag['detections_after_global_nms']}**")

        st.dataframe(pd.DataFrame(diag["tile_logs"]), use_container_width=True, hide_index=True)

        st.markdown("**Every tiled candidate (before global NMS)**")
        st.caption(
            "Red boxes are extreme, very flat boxes touching a crop edge. "
            "This is a review flag only: the dashboard does not delete them."
        )

        if not diag["candidate_df"].empty:
            suspicious_count = int(diag["candidate_df"]["Review: likely edge strip"].sum())
            st.metric(
                "Candidates flagged for visual review",
                f"{suspicious_count} / {len(diag['candidate_df'])}",
            )
            st.image(
                draw_candidate_review(original, diag["candidate_df"]),
                caption="All raw tiled candidates: red = likely edge-strip artifact; amber = other candidate",
                use_container_width=True,
            )

        st.dataframe(diag["candidate_df"], use_container_width=True, hide_index=True)
        st.download_button(
            "Download tiled candidate diagnostics CSV",
            data=diag["candidate_df"].to_csv(index=False).encode("utf-8"),
            file_name="tiled_candidate_diagnostics.csv",
            mime="text/csv",
        )

        st.markdown("**Global NMS suppression audit**")
        if diag["nms_audit_df"].empty:
            st.info("Global NMS did not suppress any candidate boxes in this run.")
        else:
            st.dataframe(diag["nms_audit_df"], use_container_width=True, hide_index=True)

        st.download_button(
            "Download NMS audit CSV",
            data=diag["nms_audit_df"].to_csv(index=False).encode("utf-8"),
            file_name="global_nms_audit.csv",
            mime="text/csv",
        )

        if original.width <= tile_size * 1.25 and original.height <= tile_size * 1.25:
            st.info(
                "This image is only slightly larger than a tile. Adaptive tiling uses "
                "one crop instead of creating near-duplicate tiles with excessive overlap."
            )


# ============================================================
# TILE-SIZE DIAGNOSTIC COMPARISON
# ============================================================

if "tile_compare" in results:
    st.subheader("Tiled inference diagnostic: 512 vs 640")
    st.caption(
        "Same image, confidence threshold, model and overlap. "
        "The edge-strip count is a review flag, not an automatic rejection rule."
    )
    tile_compare = results["tile_compare"]
    st.dataframe(
        tile_compare["table"].style.format({"Inference time (s)": "{:.3f}"}),
        use_container_width=True,
        hide_index=True,
    )
    compare_cols = st.columns(2)
    for col, size in zip(compare_cols, (512, 640)):
        with col:
            st.markdown(f"**{size}×{size} tiled candidates**")
            st.image(tile_compare["images"][size], use_container_width=True)

    st.download_button(
        "Download 512 vs 640 tile comparison CSV",
        data=tile_compare["table"].to_csv(index=False).encode("utf-8"),
        file_name="tile_size_comparison.csv",
        mime="text/csv",
    )


# ============================================================
# OPTIONAL INPUT-SCALE EXPERIMENT
# ============================================================

if "scale_sweep" in results:
    st.subheader("Full-image input-scale sweep")
    st.caption(
        "Each size has one warm-up pass followed by two timed passes. "
        "Times are medians; this is a single-image diagnostic, not a validation benchmark."
    )
    sweep = results["scale_sweep"]
    st.dataframe(
        sweep["table"].style.format(
            {
                "Mean confidence": "{:.3f}",
                "Median time (s)": "{:.3f}",
                "Run 1 (s)": "{:.3f}",
                "Run 2 (s)": "{:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    sweep_cols = st.columns(3)
    for col, size in zip(sweep_cols, (640, 960, 1280)):
        with col:
            st.markdown(f"**imgsz={size}**")
            st.image(sweep["images"][size], use_container_width=True)


# ============================================================
# IMAGE PRIORITY VISUALIZATION
# ============================================================

st.subheader("AI-assisted rescue search-priority map")
st.caption(
    "The map ranks image regions for human review. "
    "It does not determine who is most injured or in greatest danger."
)

selected_key = "tiled" if "tiled" in results else "full"
if "full" in results and "tiled" in results:
    selected_label = st.selectbox(
        "Detection set used for priority ranking",
        ["Tiled inference", "Full-image inference"],
        index=0,
    )
    selected_key = "tiled" if selected_label.startswith("Tiled") else "full"

grid_dets = results[selected_key]["dets"]
priority_table = build_search_priority(grid_dets, original.width, original.height, n=GRID_N)
grid_img = draw_priority_grid(
    original, priority_table, show_boxes_on_grid, grid_dets, grid_n=GRID_N
)

st.image(grid_img, use_container_width=True)

legend_cols = st.columns(3)
legend_cols[0].markdown("🔴 **HIGH** · Score ≥ 75")
legend_cols[1].markdown("🟡 **MEDIUM** · 50–74.9")
legend_cols[2].markdown("🔵 **LOW** · Below 50")

if not priority_table.empty:
    st.markdown("**Highest-ranked search zones**")
    top3 = priority_table.head(3)
    rank_cols = st.columns(3)
    for i, (_, item) in enumerate(top3.iterrows()):
        rank_cols[i].metric(
            f"Priority #{int(item['Rank'])} · {item['Grid cell']}",
            f"{item['Search priority score (0-100)']:.1f}/100",
            f"{int(item['Detected persons'])} detections · mean conf {item['Mean confidence']:.2f}",
        )

    with st.expander("View complete search-priority ranking"):
        display_table = priority_table[
            [
                "Rank",
                "Grid cell",
                "Detected persons",
                "Mean confidence",
                "Search priority score (0-100)",
                "Priority band",
            ]
        ].copy()
        st.dataframe(
            display_table.style.format(
                {"Mean confidence": "{:.3f}", "Search priority score (0-100)": "{:.1f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
else:
    st.info("No person detections at this confidence threshold. No search zones can be ranked.")

with st.expander("How is the search-priority score calculated?"):
    st.markdown("""
    Each detected person's bounding-box centre is assigned
    to one cell in a 5 × 5 image grid.

    **Score = 100 × [0.70 × (cell detections ÷ maximum detections in any cell) + 0.30 × mean confidence]**

    - 70% detection-count component: gives more attention to
      regions containing more detected people.
    - 30% confidence component: modestly favours regions where
      the detector is more confident.
    - HIGH: 75–100; MEDIUM: 50–74.9; LOW: below 50.

    Scores are relative to the current image and selected
    inference mode. They are not calibrated probabilities
    or urgency scores.

    A human responder must review the image and consider
    visible hazards, distress, accessibility and context
    before acting.
    """)

st.caption(
    "The grid uses discrete cell boundaries; no spatial smoothing is applied. "
    "Priority is based only on detector outputs."
)


# ============================================================
# VALIDATION EXPERIMENT RESULTS
# ============================================================

st.subheader("Validation experiment: full image vs 512 tiled")
st.markdown(
    "These are **dataset validation results**, not measurements from the uploaded image."
)

metric_df = pd.DataFrame(
    {
        "Metric": [
            "Overall recall",
            "Tiny-person recall",
            "Small-person recall",
            "Medium-person recall",
            "Large-person recall",
        ],
        "Full image": [73.67, 54.18, 75.02, 82.66, 83.67],
        "512 tiled": [77.10, 67.28, 77.07, 82.46, 81.72],
    }
)
metric_df["Change (percentage points)"] = (
    metric_df["512 tiled"] - metric_df["Full image"]
)

st.dataframe(
    metric_df.style.format(
        {
            "Full image": "{:.2f}%",
            "512 tiled": "{:.2f}%",
            "Change (percentage points)": "{:+.2f} pp",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

try:
    chart_data = metric_df.set_index("Metric")[["Full image", "512 tiled"]]
    st.bar_chart(chart_data, y_label="Recall (%)")
except Exception:
    st.bar_chart(metric_df.set_index("Metric")[["Full image", "512 tiled"]])

st.success(
    "Key result: tiny-person recall increased by "
    "**13.10 percentage points** with 512×512 tiled inference on the validation set."
)


# ============================================================
# DOWNLOAD RESULTS
# ============================================================

st.subheader("Download results")
download_cols = st.columns(3)

for key, label in [("full", "Full-image detections"), ("tiled", "Tiled detections")]:
    if key in results:
        out_img = draw_detections(original, results[key]["dets"], show_conf_labels)
        download_cols[0 if key == "full" else 1].download_button(
            f"Download {label} PNG",
            data=image_png_bytes(out_img),
            file_name=f"{key}_detections.png",
            mime="image/png",
        )

download_cols[2].download_button(
    "Download search-priority map PNG",
    data=image_png_bytes(grid_img),
    file_name="rescue_search_priority_map.png",
    mime="image/png",
)

if not priority_table.empty:
    st.download_button(
        "Download search-priority ranking CSV",
        priority_table.to_csv(index=False).encode("utf-8"),
        file_name="rescue_search_priority_ranking.csv",
        mime="text/csv",
    )

if "scale_sweep" in results:
    st.download_button(
        "Download scale-sweep CSV",
        data=results["scale_sweep"]["table"].to_csv(index=False).encode("utf-8"),
        file_name="full_image_scale_sweep.csv",
        mime="text/csv",
    )


# ============================================================
# LIMITATIONS
# ============================================================

with st.expander("Important limitations (for demo and viva)"):
    st.markdown("""
    - The detector identifies **person-like objects**; it does
      not confirm survivor status.
    - The search-priority score is an explainable image-region
      ranking based only on detection count (70%) and mean
      detector confidence (30%).
    - Video priority aggregates detection observations across
      frames. It does not track unique people, so the same person
      can contribute multiple observations.
    - Each person label uses the current cumulative ranking of
      the grid zone containing that person's bounding-box centre.
      Multiple people in the same zone share the same zone rank
      and priority band.
    - The top-right video HUD displays the three highest-ranked
      zones based on observations collected up to that frame.
    - The person-level priority label is a zone-level search
      attention indicator, not an individual rescue-urgency
      or medical triage assessment.
    - It does not identify injury, distress, entrapment,
      survivability, hazard severity, access routes or actual
      rescue urgency.
    - Tiled inference improved tiny-person recall on the
      validation set, but may perform worse on individual images.
    - Counts from an uploaded image cannot be interpreted as
      recall without ground-truth annotations.
    - This prototype does not provide real person GPS
      coordinates or rescue feasibility; human review is mandatory.
    - Results depend on image quality, camera angle, model
      confidence threshold, and training-data coverage.
    """)

st.caption(
    "Prototype for academic demonstration. Human review is required before operational decisions."
)
