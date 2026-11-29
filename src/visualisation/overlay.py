"""Bounding-box and candidate-review drawing utilities."""

from PIL import Image, ImageDraw, ImageFont

from src.utilities.geometry import clamp


def _load_font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def draw_detections(image: Image.Image, dets: list[list[float]], show_labels: bool = True) -> Image.Image:
    """Draw green person bounding boxes and optional confidence badges on an image."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    font = _load_font(max(12, int(min(img.size) * 0.022)))
    line_w = max(2, int(min(img.size) * 0.004))

    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d[:4]]
        score = d[4]
        draw.rectangle((x1, y1, x2, y2), outline=(0, 255, 110), width=line_w)

        if show_labels:
            label = f"{score:.2f}"
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            lx = clamp(x1, 0, max(0, img.width - tw - 6))
            ly = max(0, y1 - th - 7)
            draw.rectangle((lx, ly, lx + tw + 6, ly + th + 5), fill=(0, 100, 50))
            draw.text((lx + 3, ly + 2), label, fill="white", font=font)

    return img


def draw_candidate_review(image: Image.Image, candidate_df) -> Image.Image:
    """Render raw pre-NMS tiled candidates, highlighting suspected edge-strip boxes in red."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    font = _load_font(max(12, int(min(img.size) * 0.022)))
    line_w = max(2, int(min(img.size) * 0.004))

    for _, row in candidate_df.iterrows():
        x1, y1, x2, y2 = [
            int(round(row[k]))
            for k in ("Global x1", "Global y1", "Global x2", "Global y2")
        ]
        suspicious = bool(row.get("Review: likely edge strip", False))
        color = (255, 45, 45) if suspicious else (255, 190, 0)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_w)
        draw.text((max(0, x1), max(0, y1)), f"C{int(row['Candidate ID'])}", fill=color, font=font)

    return img
