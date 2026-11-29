import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


# ---------------------------------------------------------
# AEROSAR - Aerial Search & Rescue Intelligence System
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = {
    "V3 - Fine-tuned model (recommended)": (
        ROOT / "training" / "disaster_rescue_v3_finetune_960" / "weights" / "best.pt"
    ),
    "V2 - Baseline model": (
        ROOT / "training" / "disaster_rescue_v2-4" / "weights" / "best.pt"
    ),
}

st.set_page_config(
    page_title="AEROSAR | Search & Rescue Intelligence",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------

@st.cache_resource
def load_model(checkpoint_path):
    """Load and cache a YOLO checkpoint."""
    return YOLO(checkpoint_path)


# ---------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------

def run_yolo(model, image, image_size, confidence, iou_threshold):
    """Run YOLO on one image and return boxes in original-image coordinates."""
    device = 0 if torch.cuda.is_available() else "cpu"

    result = model.predict(
        source=np.asarray(image.convert("RGB")),
        imgsz=image_size,
        conf=confidence,
        iou=iou_threshold,
        device=device,
        max_det=500,
        verbose=False,
    )[0]

    detections = []
    if result.boxes is None:
        return detections

    for box in result.boxes:
        xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
        score = float(box.conf[0].detach().cpu().item())
        class_id = int(box.cls[0].detach().cpu().item())

        detections.append({
            "x1": float(xyxy[0]),
            "y1": float(xyxy[1]),
            "x2": float(xyxy[2]),
            "y2": float(xyxy[3]),
            "confidence": score,
            "class_id": class_id,
            "class_name": model.names.get(class_id, str(class_id)),
        })

    return detections


def tile_positions(length, tile_size, overlap):
    """Generate tile starts and ensure the far image edge is included."""
    if length <= tile_size:
        return [0]

    stride = max(1, int(tile_size * (1 - overlap)))
    positions = list(range(0, length - tile_size + 1, stride))

    final_position = length - tile_size
    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def calculate_iou(box_a, box_b):
    """Calculate IoU for two xyxy boxes."""
    x_left = max(box_a["x1"], box_b["x1"])
    y_top = max(box_a["y1"], box_b["y1"])
    x_right = min(box_a["x2"], box_b["x2"])
    y_bottom = min(box_a["y2"], box_b["y2"])

    intersection = max(0.0, x_right - x_left) * max(0.0, y_bottom - y_top)

    area_a = max(0.0, box_a["x2"] - box_a["x1"]) * max(
        0.0, box_a["y2"] - box_a["y1"]
    )
    area_b = max(0.0, box_b["x2"] - box_b["x1"]) * max(
        0.0, box_b["y2"] - box_b["y1"]
    )

    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def global_nms(detections, threshold=0.50):
    """
    Confidence-sorted global NMS for tile predictions.
    The current project detects the person class only, so class-wise separation
    is not needed here. If multiple classes are added, make this class-aware.
    """
    ordered = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    kept = []
    for candidate in ordered:
        if all(calculate_iou(candidate, accepted) <= threshold for accepted in kept):
            kept.append(candidate)

    return kept


def run_tiled_inference(
    model, image, tile_size, overlap, confidence, iou_threshold
):
    """Run overlapping crops, restore coordinates, then apply global NMS."""
    width, height = image.size
    x_positions = tile_positions(width, tile_size, overlap)
    y_positions = tile_positions(height, tile_size, overlap)

    all_detections = []
    total_tiles = len(x_positions) * len(y_positions)

    progress = st.progress(0, text="Processing image tiles...")
    completed = 0

    for y in y_positions:
        for x in x_positions:
            right = min(x + tile_size, width)
            bottom = min(y + tile_size, height)
            crop = image.crop((x, y, right, bottom))

            tile_detections = run_yolo(
                model,
                crop,
                tile_size,
                confidence,
                iou_threshold,
            )

            for detection in tile_detections:
                detection["x1"] += x
                detection["x2"] += x
                detection["y1"] += y
                detection["y2"] += y
                all_detections.append(detection)

            completed += 1
            progress.progress(
                completed / total_tiles,
                text=f"Processing tile {completed}/{total_tiles}",
            )

    progress.empty()

    # FIX: use the sidebar's selected IoU threshold instead of hardcoding 0.50.
    return global_nms(all_detections, threshold=iou_threshold), total_tiles


# ---------------------------------------------------------
# Region analysis
# ---------------------------------------------------------

def analyse_regions(detections, width, height, grid_size):
    """Assign each detection to the grid cell containing its box centre."""
    cells = [
        {
            "region": f"R{row + 1}-C{col + 1}",
            "row": row,
            "col": col,
            "detections": [],
        }
        for row in range(grid_size)
        for col in range(grid_size)
    ]

    cell_width = width / grid_size
    cell_height = height / grid_size

    for detection in detections:
        centre_x = (detection["x1"] + detection["x2"]) / 2
        centre_y = (detection["y1"] + detection["y2"]) / 2

        col = min(grid_size - 1, max(0, int(centre_x / cell_width)))
        row = min(grid_size - 1, max(0, int(centre_y / cell_height)))
        cells[row * grid_size + col]["detections"].append(detection)

    maximum_count = max(
        (len(cell["detections"]) for cell in cells),
        default=0,
    )

    rows = []
    for cell in cells:
        items = cell["detections"]
        count = len(items)

        average_confidence = (
            float(np.mean([item["confidence"] for item in items]))
            if count else 0.0
        )
        density_score = count / maximum_count if maximum_count else 0.0

        # Experimental image-review score, not rescue urgency.
        score = (0.70 * density_score) + (0.30 * average_confidence)

        if count == 0:
            priority = "No detections"
        elif score >= 0.65:
            priority = "High"
        elif score >= 0.30:
            priority = "Medium"
        else:
            priority = "Low"

        rows.append({
            "Region": cell["region"],
            "People detected": count,
            "Average confidence": round(average_confidence, 3),
            "Review score": round(score, 3),
            "Review priority": priority,
            "row": cell["row"],
            "col": cell["col"],
        })

    return rows


# ---------------------------------------------------------
# Visualisation
# ---------------------------------------------------------

def draw_detections(image, detections):
    """Draw uncluttered boxes and compact numbered markers."""
    output = image.copy().convert("RGB")
    draw = ImageDraw.Draw(output)

    try:
        font_size = max(12, min(18, output.width // 55))
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    line_width = max(2, min(5, output.width // 250))
    marker_size = max(18, min(26, output.width // 35))

    valid_boxes = []
    for detection in detections:
        x1 = max(0, min(output.width - 1, int(detection["x1"])))
        y1 = max(0, min(output.height - 1, int(detection["y1"])))
        x2 = max(0, min(output.width - 1, int(detection["x2"])))
        y2 = max(0, min(output.height - 1, int(detection["y2"])))
        if x2 > x1 and y2 > y1:
            valid_boxes.append((x1, y1, x2, y2))

    for x1, y1, x2, y2 in valid_boxes:
        draw.rectangle(
            (x1, y1, x2, y2),
            outline="#00D9F5",
            width=line_width,
        )

    for index, (x1, y1, x2, y2) in enumerate(valid_boxes, start=1):
        mx = min(max(x1, 0), max(0, output.width - marker_size))
        my = min(max(y1, 0), max(0, output.height - marker_size))

        draw.rounded_rectangle(
            (mx, my, mx + marker_size, my + marker_size),
            radius=4,
            fill="#003B49",
            outline="#FFFFFF",
            width=1,
        )

        label = str(index)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        draw.text(
            (
                mx + (marker_size - text_width) / 2,
                my + (marker_size - text_height) / 2 - 1,
            ),
            label,
            fill="white",
            font=font,
        )

    return output


def draw_heatmap(image, region_rows, grid_size):
    output = image.convert("RGBA")
    overlay = Image.new("RGBA", output.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    width, height = image.size
    cell_width = width / grid_size
    cell_height = height / grid_size

    colors = {
        "High": (255, 65, 65, 95),
        "Medium": (255, 190, 40, 85),
        "Low": (40, 190, 100, 65),
        "No detections": (120, 120, 120, 35),
    }

    for region in region_rows:
        x1 = int(region["col"] * cell_width)
        y1 = int(region["row"] * cell_height)
        x2 = int((region["col"] + 1) * cell_width)
        y2 = int((region["row"] + 1) * cell_height)

        draw.rectangle(
            (x1, y1, x2, y2),
            fill=colors[region["Review priority"]],
            outline=(255, 255, 255, 210),
            width=2,
        )
        draw.text(
            (x1 + 7, y1 + 7),
            f"{region['Region']} | {region['People detected']}",
            fill=(255, 255, 255, 255),
        )

    return Image.alpha_composite(output, overlay).convert("RGB")


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

st.title("🚁 AEROSAR")
st.subheader("Aerial Search & Rescue Intelligence System")
st.caption(
    "Person detection • Spatial analysis • Search-area review prioritisation"
)

with st.sidebar:
    st.header("Analysis settings")

    model_choice = st.selectbox("Detection model", list(CHECKPOINTS.keys()))
    checkpoint = CHECKPOINTS[model_choice]

    image_size = st.selectbox(
        "Inference image size",
        [640, 960, 1280],
        index=1,
    )

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    nms_iou = st.slider(
        "YOLO / global NMS IoU threshold",
        min_value=0.30,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help="Used by YOLO NMS and by global duplicate suppression after tiled inference.",
    )

    st.divider()
    st.subheader("Inference mode")

    inference_mode = st.radio(
        "Choose processing method",
        ["Full image", "Tiled inference"],
    )

    tile_size = 640
    overlap = 0.25

    if inference_mode == "Tiled inference":
        tile_size = st.selectbox(
            "Tile size",
            [512, 640, 768, 960],
            index=1,
        )
        overlap = st.slider(
            "Tile overlap",
            min_value=0.10,
            max_value=0.50,
            value=0.25,
            step=0.05,
        )

    st.divider()
    grid_size = st.selectbox(
        "Spatial analysis grid",
        [3, 4, 5, 6],
        index=1,
    )

    st.caption("The current model detects the person class only.")


# ---------------------------------------------------------
# Checkpoint and upload
# ---------------------------------------------------------

if not checkpoint.is_file():
    st.error(f"Checkpoint not found: {checkpoint}")
    st.info(
        "Check that the V2 and V3 checkpoint files exist in their expected "
        "training folders."
    )
    st.stop()

uploaded_file = st.file_uploader(
    "Upload an aerial or disaster-zone image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is None:
    # FIX: remove old results when the upload is cleared.
    st.session_state.pop("aerosar_result", None)

    st.info("Upload an image to begin analysis.")
    st.markdown("### System workflow")
    st.markdown(
        """
        1. **Input:** Upload an aerial image.
        2. **Detection:** YOLO identifies visible people.
        3. **Spatial analysis:** Detected people are assigned to image-grid regions.
        4. **Prioritisation:** Regions receive an experimental review-priority score.
        5. **Export:** Download annotated images and structured detection results.
        """
    )
    st.warning(
        "This prototype detects people only. It does not determine whether "
        "a person is injured, trapped, alive, or in immediate danger. "
        "Review priority is not a medical or rescue-urgency assessment."
    )
    st.stop()


# FIX: use file content hash as well as settings, so replacing an image with
# another image of the same name and size cannot display stale results.
file_bytes = uploaded_file.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()

current_signature = (
    file_hash,
    model_choice,
    image_size,
    confidence,
    nms_iou,
    inference_mode,
    tile_size,
    overlap,
    grid_size,
)

previous_result = st.session_state.get("aerosar_result")
if previous_result and previous_result.get("signature") != current_signature:
    st.session_state.pop("aerosar_result", None)


try:
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
except Exception as error:
    st.error(f"Could not open this image: {error}")
    st.stop()

st.markdown("### Input image")
st.image(
    image,
    caption=f"Uploaded image — {image.width} × {image.height}",
    use_container_width=True,
)


# ---------------------------------------------------------
# Run analysis
# ---------------------------------------------------------

if st.button("Run AEROSAR analysis", type="primary", use_container_width=True):
    with st.spinner(f"Loading {model_choice}..."):
        try:
            model = load_model(str(checkpoint))
        except Exception as error:
            st.error(f"Model loading failed: {error}")
            st.stop()

    start_time = time.perf_counter()

    try:
        if inference_mode == "Full image":
            detections = run_yolo(
                model,
                image,
                image_size,
                confidence,
                nms_iou,
            )
            tile_count = 1
        else:
            detections, tile_count = run_tiled_inference(
                model,
                image,
                tile_size,
                overlap,
                confidence,
                nms_iou,
            )

        elapsed = time.perf_counter() - start_time

        region_rows = analyse_regions(
            detections,
            image.width,
            image.height,
            grid_size,
        )

        annotated = draw_detections(image, detections)
        heatmap = draw_heatmap(image, region_rows, grid_size)

        st.session_state["aerosar_result"] = {
            "signature": current_signature,
            "detections": detections,
            "regions": region_rows,
            "annotated": annotated,
            "heatmap": heatmap,
            "elapsed": elapsed,
            "tile_count": tile_count,
            "model": model_choice,
            "mode": inference_mode,
            "image_size": image_size,
            "confidence": confidence,
            "nms_iou": nms_iou,
            "tile_size": tile_size if inference_mode == "Tiled inference" else None,
            "overlap": overlap if inference_mode == "Tiled inference" else None,
            "width": image.width,
            "height": image.height,
            "filename": uploaded_file.name,
            "file_sha256": file_hash,
        }

    except Exception as error:
        st.error(f"Inference failed: {error}")
        st.exception(error)
        st.stop()


# ---------------------------------------------------------
# Display stored results
# ---------------------------------------------------------

if "aerosar_result" in st.session_state:
    result = st.session_state["aerosar_result"]

    st.divider()
    st.markdown("## Analysis results")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("People detected", len(result["detections"]))
    with col2:
        st.metric("Inference time", f"{result['elapsed']:.2f} s")
    with col3:
        st.metric("Image regions", len(result["regions"]))
    with col4:
        st.metric("Tiles processed", result["tile_count"])

    st.caption(
        f"Model: {result['model']} | Mode: {result['mode']} | "
        f"Image: {result['width']} × {result['height']} | "
        f"Confidence: {result['confidence']:.2f} | "
        f"NMS IoU: {result['nms_iou']:.2f}"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Detection results",
        "Priority heatmap",
        "Region analysis",
        "Export & methodology",
    ])

    with tab1:
        st.markdown("### Detected people")
        st.image(
            result["annotated"],
            caption=(
                "Numbered boxes identify model detections. IDs are display "
                "markers, not verified survivor identities."
            ),
            use_container_width=True,
        )

        if result["detections"]:
            st.info(
                "A detection is a model prediction, not confirmation of a "
                "distinct survivor. Crowded scenes and tiled inference can "
                "produce missed or duplicate detections. Human review is required."
            )

            detection_table = [
                {
                    "ID": index,
                    "Class": item["class_name"],
                    "Confidence": round(item["confidence"], 3),
                    "X1": round(item["x1"], 1),
                    "Y1": round(item["y1"], 1),
                    "X2": round(item["x2"], 1),
                    "Y2": round(item["y2"], 1),
                }
                for index, item in enumerate(result["detections"], start=1)
            ]

            st.dataframe(
                pd.DataFrame(detection_table),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.warning(
                "No detections at the selected confidence threshold. "
                "Try a lower threshold or tiled inference. A zero-detection "
                "result does not prove that no people are present."
            )

    with tab2:
        st.markdown("### Spatial review-priority heatmap")
        st.image(
            result["heatmap"],
            caption="Grid regions coloured by experimental review priority",
            use_container_width=True,
        )
        st.markdown(
            """
            **Legend**

            - 🔴 **High:** relatively higher detected-person concentration and confidence.
            - 🟡 **Medium:** intermediate review score.
            - 🟢 **Low:** lower relative review score.
            - Grey: no detections.

            These labels guide image review only. They do not represent rescue urgency.
            """
        )

    with tab3:
        st.markdown("### Region-level analysis")
        region_df = pd.DataFrame(result["regions"])
        display_df = region_df[
            [
                "Region",
                "People detected",
                "Average confidence",
                "Review score",
                "Review priority",
            ]
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Detection distribution")
        chart_df = display_df.set_index("Region")[["People detected"]]
        st.bar_chart(chart_df)

    with tab4:
        st.markdown("### Export results")

        detection_export = [
            {
                "detection_id": index,
                **item,
            }
            for index, item in enumerate(result["detections"], start=1)
        ]

        export_data = {
            "project": "AEROSAR",
            "input_image": result["filename"],
            "input_image_sha256": result["file_sha256"],
            "model": result["model"],
            "inference_mode": result["mode"],
            "inference_image_size": result["image_size"],
            "confidence_threshold": result["confidence"],
            "nms_iou_threshold": result["nms_iou"],
            "tile_size": result["tile_size"],
            "tile_overlap": result["overlap"],
            "image_width": result["width"],
            "image_height": result["height"],
            "inference_time_seconds": round(result["elapsed"], 4),
            "tiles_processed": result["tile_count"],
            "person_detection_count": len(detection_export),
            "detections": detection_export,
            "regions": result["regions"],
            "limitations": [
                "The current model detects the person class only.",
                "No validated hazard detection is implemented.",
                "Review priority is not a measure of rescue urgency.",
                "Image coordinates are not GPS coordinates.",
                "Model predictions can include false positives and missed people.",
                "Human verification is required before operational decisions.",
            ],
        }

        csv_buffer = io.StringIO()
        pd.DataFrame(detection_export).to_csv(csv_buffer, index=False)

        st.download_button(
            "Download detections (CSV)",
            data=csv_buffer.getvalue(),
            file_name="aerosar_detections.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.download_button(
            "Download complete report data (JSON)",
            data=json.dumps(export_data, indent=2),
            file_name="aerosar_analysis.json",
            mime="application/json",
            use_container_width=True,
        )

        image_buffer = io.BytesIO()
        result["annotated"].save(image_buffer, format="PNG")

        st.download_button(
            "Download annotated image (PNG)",
            data=image_buffer.getvalue(),
            file_name="aerosar_annotated.png",
            mime="image/png",
            use_container_width=True,
        )

        heatmap_buffer = io.BytesIO()
        result["heatmap"].save(heatmap_buffer, format="PNG")

        st.download_button(
            "Download priority heatmap (PNG)",
            data=heatmap_buffer.getvalue(),
            file_name="aerosar_priority_heatmap.png",
            mime="image/png",
            use_container_width=True,
        )

        st.divider()
        st.markdown("### Methodology and limitations")

        st.write(
            "AEROSAR uses a YOLO person detector to identify visible people "
            "in aerial imagery. Full-image inference processes the image as "
            "one input. Tiled inference processes overlapping crops, restores "
            "their detections to original-image coordinates, and applies "
            "global non-maximum suppression to reduce duplicate boxes."
        )

        st.write(
            "The image is divided into a configurable grid. Each detection "
            "is assigned to the region containing its bounding-box centre. "
            "The review score combines relative detection count (70%) and "
            "average detection confidence (30%)."
        )

        st.warning(
            "The score is an experimental image-review aid. It is not "
            "validated as a measure of human need, danger, or rescue priority. "
            "The current dataset and model do not support claims of fire, "
            "flood, rubble, building-collapse, or road-blockage detection."
        )

st.divider()
st.caption("AEROSAR | Academic prototype | Human verification required")
