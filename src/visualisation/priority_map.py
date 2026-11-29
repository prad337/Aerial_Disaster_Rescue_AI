"""Grid-based search-priority scoring and heatmap/HUD visualisations."""

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.utilities.geometry import clamp


def _load_font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _priority_band(score: float) -> str:
    if score >= 75:
        return "HIGH"
    if score >= 50:
        return "MEDIUM"
    return "LOW"


def build_search_priority(dets: list[list[float]], width: int, height: int, n: int = 5) -> pd.DataFrame:
    """Rank 5x5 image cells using 70% relative detection count and 30% mean confidence."""
    cells = [[[] for _ in range(n)] for _ in range(n)]
    for det in dets:
        cx = (det[0] + det[2]) / 2.0
        cy = (det[1] + det[3]) / 2.0
        col = clamp(int(cx / max(width, 1) * n), 0, n - 1)
        row = clamp(int(cy / max(height, 1) * n), 0, n - 1)
        cells[row][col].append(float(det[4]))

    max_count = max((len(cells[r][c]) for r in range(n) for c in range(n)), default=0)
    rows = []
    for r in range(n):
        for c in range(n):
            scores = cells[r][c]
            count = len(scores)
            if count == 0:
                continue
            mean_conf = float(np.mean(scores))
            count_component = count / max(max_count, 1)
            score = 100.0 * (0.70 * count_component + 0.30 * mean_conf)
            rows.append(
                {
                    "Grid cell": f"Row {r + 1}, Column {c + 1}",
                    "Row": r + 1,
                    "Column": c + 1,
                    "Detected persons": count,
                    "Mean confidence": mean_conf,
                    "Count component (0-1)": count_component,
                    "Search priority score (0-100)": score,
                    "Priority band": _priority_band(score),
                }
            )

    rows.sort(
        key=lambda item: (
            -item["Search priority score (0-100)"],
            -item["Detected persons"],
            item["Row"],
            item["Column"],
        )
    )
    for rank, item in enumerate(rows, start=1):
        item["Rank"] = rank
    return pd.DataFrame(rows)


def build_video_search_priority(zone_stats: dict, n: int = 5) -> pd.DataFrame:
    """Build cumulative 5x5 grid ranking from video detection observations."""
    max_count = max(
        (len(zone_stats[(r, c)]["confidences"]) for r in range(n) for c in range(n)),
        default=0,
    )
    rows = []
    for r in range(n):
        for c in range(n):
            stats = zone_stats[(r, c)]
            observations = stats["confidences"]
            if not observations:
                continue
            count = len(observations)
            mean_conf = float(np.mean(observations))
            count_component = count / max(max_count, 1)
            score = 100.0 * (0.70 * count_component + 0.30 * mean_conf)
            rows.append(
                {
                    "Grid cell": f"Row {r + 1}, Column {c + 1}",
                    "Row": r + 1,
                    "Column": c + 1,
                    "Detection observations": count,
                    "Frames with detections": len(stats["frames"]),
                    "Mean confidence": mean_conf,
                    "Count component (0-1)": count_component,
                    "Search priority score (0-100)": score,
                    "Priority band": _priority_band(score),
                    "First detected (s)": stats["first"],
                    "Last detected (s)": stats["last"],
                }
            )

    rows.sort(
        key=lambda item: (
            -item["Search priority score (0-100)"],
            -item["Detection observations"],
            item["Row"],
            item["Column"],
        )
    )
    for rank, item in enumerate(rows, start=1):
        item["Rank"] = rank
    return pd.DataFrame(rows)


def draw_video_person_priority_labels(image: Image.Image, dets, priority_df, grid_n: int = 5) -> Image.Image:
    """Draw zone-priority-coloured bounding boxes on every detected person in a video frame."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    min_dim = min(img.size)
    font = _load_font(max(11, int(min_dim * 0.018)))

    zone_lookup = {}
    if priority_df is not None and not priority_df.empty:
        for _, item in priority_df.iterrows():
            key = (int(item["Row"]) - 1, int(item["Column"]) - 1)
            zone_lookup[key] = {
                "rank": int(item["Rank"]),
                "band": str(item["Priority band"]),
            }

    band_colors = {
        "HIGH": (220, 45, 45),
        "MEDIUM": (235, 160, 20),
        "LOW": (40, 105, 220),
    }
    unranked_color = (105, 105, 105)
    line_width = max(2, int(min_dim * 0.0035))

    for det in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in det[:4]]
        confidence = float(det[4])
        cx = (float(det[0]) + float(det[2])) / 2.0
        cy = (float(det[1]) + float(det[3])) / 2.0

        col = clamp(int(cx / max(img.width, 1) * grid_n), 0, grid_n - 1)
        row = clamp(int(cy / max(img.height, 1) * grid_n), 0, grid_n - 1)
        zone = zone_lookup.get((row, col))

        if zone is not None:
            color = band_colors.get(zone["band"], unranked_color)
            label = f"P{zone['rank']} | R{row + 1}C{col + 1} | {zone['band']} | {confidence:.2f}"
        else:
            color = unranked_color
            label = f"UNRANKED | R{row + 1}C{col + 1} | {confidence:.2f}"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)

        bbox = draw.textbbox((0, 0), label, font=font)
        plate_width = (bbox[2] - bbox[0]) + 10
        plate_height = (bbox[3] - bbox[1]) + 7
        label_x = clamp(x1, 0, max(0, img.width - plate_width))
        label_y = y1 - plate_height - 2
        if label_y < 0:
            label_y = min(img.height - plate_height, y1 + 2)

        draw.rounded_rectangle(
            (label_x, label_y, label_x + plate_width, label_y + plate_height),
            radius=3,
            fill=color,
        )
        draw.text((label_x + 5, label_y + 3), label, fill=(255, 255, 255), font=font)

    return img


def draw_video_priority_overlay(image: Image.Image, priority_df, timestamp: float) -> Image.Image:
    """Overlay a top-right cumulative search-priority HUD onto a video frame."""
    img = image.convert("RGBA").copy()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    title_font = _load_font(max(12, int(min(img.size) * 0.019)))
    font = _load_font(max(10, int(min(img.size) * 0.014)))

    margin = max(8, int(min(img.size) * 0.015))
    panel_width = min(int(img.width * 0.42), 330)
    line_height = max(16, int(min(img.size) * 0.025))

    top_items = (
        priority_df.head(3)
        if priority_df is not None and not priority_df.empty
        else pd.DataFrame()
    )
    panel_height = margin * 2 + line_height * (2 + len(top_items))

    x1 = img.width - panel_width - margin
    y1 = margin
    x2 = img.width - margin
    y2 = y1 + panel_height

    draw.rounded_rectangle(
        (x1, y1, x2, y2),
        radius=9,
        fill=(0, 0, 0, 185),
        outline=(255, 255, 255, 100),
        width=1,
    )
    draw.text((x1 + 10, y1 + 7), "SEARCH PRIORITY", fill=(255, 255, 255, 255), font=title_font)
    draw.text((x1 + 10, y1 + 7 + line_height), f"Time: {timestamp:.1f}s", fill=(220, 220, 220, 255), font=font)

    current_y = y1 + 7 + line_height * 2
    band_colors = {
        "HIGH": (255, 75, 75, 255),
        "MEDIUM": (255, 190, 45, 255),
        "LOW": (80, 155, 255, 255),
    }

    if top_items.empty:
        draw.text((x1 + 10, current_y), "No priority zones yet", fill=(255, 255, 255, 255), font=font)
    else:
        for _, item in top_items.iterrows():
            color = band_colors.get(str(item["Priority band"]), (255, 255, 255, 255))
            label = (
                f"P{int(item['Rank'])}  R{int(item['Row'])}C{int(item['Column'])}  "
                f"{item['Priority band']}  {float(item['Search priority score (0-100)']):.0f}"
            )
            draw.text((x1 + 10, current_y), label, fill=color, font=font)
            current_y += line_height

    return Image.alpha_composite(img, overlay).convert("RGB")


def draw_priority_grid(
    image: Image.Image,
    priority_df,
    show_boxes: bool = False,
    dets=None,
    grid_n: int = 5,
) -> Image.Image:
    """Render a translucent 5x5 search-priority overlay on an image."""
    img = image.convert("RGB").copy()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)

    w, h = img.size
    cell_w = w / grid_n
    cell_h = h / grid_n

    lookup = {}
    if priority_df is not None and not priority_df.empty:
        for _, item in priority_df.iterrows():
            lookup[(int(item["Row"]) - 1, int(item["Column"]) - 1)] = item

    palette = {
        "LOW": (45, 100, 220),
        "MEDIUM": (255, 190, 35),
        "HIGH": (225, 45, 45),
    }

    for r in range(grid_n):
        for c in range(grid_n):
            item = lookup.get((r, c))
            if item is None:
                continue
            score = float(item["Search priority score (0-100)"])
            color = palette[str(item["Priority band"])]
            alpha = int(55 + 125 * min(score / 100.0, 1.0))
            od.rectangle(
                (int(c * cell_w), int(r * cell_h), int((c + 1) * cell_w), int((r + 1) * cell_h)),
                fill=(*color, alpha),
            )

    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    font = _load_font(max(12, int(min(w, h) * 0.028)))
    small = _load_font(max(10, int(min(w, h) * 0.019)))

    for r in range(grid_n):
        for c in range(grid_n):
            x1 = int(c * cell_w)
            y1 = int(r * cell_h)
            x2 = int((c + 1) * cell_w)
            y2 = int((r + 1) * cell_h)

            d.rectangle((x1, y1, x2, y2), outline=(255, 255, 255), width=max(2, int(min(w, h) * 0.004)))
            item = lookup.get((r, c))
            if item is None:
                label = f"R{r + 1} C{c + 1}  |  —"
            else:
                label = f"#{int(item['Rank'])}  {float(item['Search priority score (0-100)']):.0f}/100"

            bb = d.textbbox((0, 0), label, font=small)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            d.rectangle((x1 + 3, y1 + 3, x1 + tw + 13, y1 + th + 11), fill=(0, 0, 0, 175))
            d.text((x1 + 8, y1 + 7), label, fill=(255, 255, 255), font=small)

            if item is not None:
                d.text(
                    (x1 + 8, y1 + 9 + th),
                    f"{int(item['Detected persons'])} person(s)",
                    fill=(255, 255, 255),
                    font=font,
                )

    if show_boxes and dets:
        for dd in dets:
            d.rectangle(tuple(int(v) for v in dd[:4]), outline=(0, 255, 110), width=max(1, int(min(w, h) * 0.003)))

    return img
