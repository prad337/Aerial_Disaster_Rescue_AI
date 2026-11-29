
from pathlib import Path
from collections import Counter
from PIL import Image
import csv
import json
import math
from datetime import datetime

# YOUR EXISTING DATASET
ROOT = Path(r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3")

SPLITS = ["train", "val", "test"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# C2A YAML: class 0 = person
EXPECTED_CLASS = 0

# Match the project's evaluation size convention
REFERENCE_SIZE = 960
TINY_LIMIT = 16
SMALL_LIMIT = 32
MEDIUM_LIMIT = 64
EXTREME_ASPECT_RATIO = 5.0

OUTPUT = Path(__file__).resolve().parent / "audit_reports"


def save_csv(filename, rows, columns):
    with open(OUTPUT / filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not ROOT.exists():
        print("ERROR: Dataset folder not found:")
        print(ROOT)
        return

    OUTPUT.mkdir(exist_ok=True)

    image_report = []
    box_report = []
    issue_report = []
    summary = {}

    print("=" * 60)
    print("C2A DATASET AUDIT - READ ONLY")
    print("=" * 60)
    print("Dataset:", ROOT)
    print("Original dataset will NOT be modified.\n")

    overall = Counter()

    for split in SPLITS:
        print(f"\nScanning {split}...")

        image_dir = ROOT / split / "images"
        label_dir = ROOT / split / "labels"

        stats = Counter()

        if not image_dir.exists() or not label_dir.exists():
            issue_report.append({
                "split": split,
                "file": "",
                "line": "",
                "issue": "MISSING_DIRECTORY",
                "details": "Missing images or labels directory"
            })
            continue

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        labels = sorted(label_dir.rglob("*.txt"))

        image_map = {
            p.relative_to(image_dir).with_suffix("").as_posix().lower(): p
            for p in images
        }

        label_map = {
            p.relative_to(label_dir).with_suffix("").as_posix().lower(): p
            for p in labels
        }

        stats["images"] = len(images)
        stats["label_files"] = len(labels)

        for key, img_path in image_map.items():

            label_path = label_map.get(key)

            row = {
                "split": split,
                "image": str(img_path),
                "label": str(label_path) if label_path else "",
                "image_width": "",
                "image_height": "",
                "person_boxes": 0,
                "status": ""
            }

            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception as e:
                row["status"] = "IMAGE_READ_ERROR"
                stats["image_errors"] += 1
                issue_report.append({
                    "split": split,
                    "file": str(img_path),
                    "line": "",
                    "issue": "IMAGE_READ_ERROR",
                    "details": str(e)
                })
                image_report.append(row)
                continue

            row["image_width"] = width
            row["image_height"] = height

            if label_path is None:
                row["status"] = "MISSING_LABEL"
                stats["missing_labels"] += 1
                issue_report.append({
                    "split": split,
                    "file": str(img_path),
                    "line": "",
                    "issue": "MISSING_LABEL",
                    "details": "No matching label file"
                })
                image_report.append(row)
                continue

            try:
                lines = label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
            except Exception as e:
                row["status"] = "LABEL_READ_ERROR"
                stats["label_errors"] += 1
                issue_report.append({
                    "split": split,
                    "file": str(label_path),
                    "line": "",
                    "issue": "LABEL_READ_ERROR",
                    "details": str(e)
                })
                image_report.append(row)
                continue

            valid_lines = [
                (i + 1, line.strip())
                for i, line in enumerate(lines)
                if line.strip()
            ]

            if not valid_lines:
                row["status"] = "EMPTY_LABEL"
                stats["empty_labels"] += 1
                image_report.append(row)
                continue

            row["status"] = "LABELED"

            for line_number, line in valid_lines:
                parts = line.split()

                if len(parts) != 5:
                    stats["malformed_rows"] += 1
                    issue_report.append({
                        "split": split,
                        "file": str(label_path),
                        "line": line_number,
                        "issue": "WRONG_FIELD_COUNT",
                        "details": f"Expected 5 values, got {len(parts)}"
                    })
                    continue

                try:
                    values = list(map(float, parts))
                    if not all(math.isfinite(v) for v in values):
                        raise ValueError("Non-finite value")
                    class_id, xc, yc, bw, bh = values
                except Exception as e:
                    stats["malformed_rows"] += 1
                    issue_report.append({
                        "split": split,
                        "file": str(label_path),
                        "line": line_number,
                        "issue": "INVALID_NUMBERS",
                        "details": str(e)
                    })
                    continue

                flags = []

                if not class_id.is_integer():
                    flags.append("NON_INTEGER_CLASS_ID")

                if class_id != EXPECTED_CLASS:
                    flags.append("UNEXPECTED_CLASS_ID")

                if not (0 <= xc <= 1 and 0 <= yc <= 1):
                    flags.append("CENTER_OUT_OF_RANGE")

                if not (0 < bw <= 1 and 0 < bh <= 1):
                    flags.append("SIZE_OUT_OF_RANGE")

                x1 = xc - bw / 2
                y1 = yc - bh / 2
                x2 = xc + bw / 2
                y2 = yc + bh / 2

                if x1 < -1e-6 or y1 < -1e-6 or x2 > 1 + 1e-6 or y2 > 1 + 1e-6:
                    flags.append("BOX_OUTSIDE_IMAGE")

                box_width = bw * width
                box_height = bh * height

                aspect = max(box_width, box_height) / max(
                    min(box_width, box_height), 1e-12
                )

                scaled_longest = (
                    max(box_width, box_height)
                    * REFERENCE_SIZE / max(width, height)
                )

                if scaled_longest <= TINY_LIMIT:
                    size = "TINY"
                    stats["tiny_boxes"] += 1
                elif scaled_longest <= SMALL_LIMIT:
                    size = "SMALL"
                    stats["small_boxes"] += 1
                elif scaled_longest <= MEDIUM_LIMIT:
                    size = "MEDIUM"
                    stats["medium_boxes"] += 1
                else:
                    size = "LARGE"
                    stats["large_boxes"] += 1

                if aspect >= EXTREME_ASPECT_RATIO:
                    flags.append("EXTREME_ASPECT_RATIO")
                    stats["extreme_aspect_boxes"] += 1

                if min(box_width, box_height) < 2:
                    flags.append("UNDER_2_PIXELS")

                if flags:
                    for flag in flags:
                        issue_report.append({
                            "split": split,
                            "file": str(label_path),
                            "line": line_number,
                            "issue": flag,
                            "details": (
                                f"box={box_width:.2f}x{box_height:.2f}px; "
                                f"aspect={aspect:.2f}; "
                                f"flags={','.join(flags)}"
                            )
                        })

                box_report.append({
                    "split": split,
                    "image": str(img_path),
                    "label": str(label_path),
                    "line": line_number,
                    "class_id": class_id,
                    "box_width_px": round(box_width, 3),
                    "box_height_px": round(box_height, 3),
                    "aspect_ratio": round(aspect, 3),
                    "longest_side_at_960": round(scaled_longest, 3),
                    "size_bucket": size,
                    "flags": ";".join(flags)
                })

                stats["boxes"] += 1

                if class_id == EXPECTED_CLASS:
                    row["person_boxes"] += 1

            image_report.append(row)

        for key, label_path in label_map.items():
            if key not in image_map:
                stats["orphan_labels"] += 1
                issue_report.append({
                    "split": split,
                    "file": str(label_path),
                    "line": "",
                    "issue": "ORPHAN_LABEL",
                    "details": "No matching image"
                })

        summary[split] = dict(stats)
        overall.update(stats)

        print(
            f"Images: {stats['images']}, "
            f"Boxes: {stats['boxes']}, "
            f"Extreme aspect boxes: {stats['extreme_aspect_boxes']}, "
            f"Missing labels: {stats['missing_labels']}, "
            f"Empty labels: {stats['empty_labels']}"
        )

    save_csv(
        "c2a_image_audit.csv",
        image_report,
        ["split", "image", "label", "image_width",
         "image_height", "person_boxes", "status"]
    )

    save_csv(
        "c2a_box_audit.csv",
        box_report,
        ["split", "image", "label", "line", "class_id",
         "box_width_px", "box_height_px", "aspect_ratio",
         "longest_side_at_960", "size_bucket", "flags"]
    )

    save_csv(
        "c2a_label_issues.csv",
        issue_report,
        ["split", "file", "line", "issue", "details"]
    )

    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(ROOT),
        "read_only": True,
        "splits": summary,
        "overall": dict(overall)
    }

    (OUTPUT / "c2a_audit_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    with open(OUTPUT / "c2a_audit_summary.txt", "w", encoding="utf-8") as f:
        f.write("C2A DATASET AUDIT\n")
        f.write(f"Dataset: {ROOT}\n")
        f.write("READ ONLY - original files untouched\n\n")

        for split, data in summary.items():
            f.write(f"\n[{split}]\n")
            for key, value in data.items():
                f.write(f"{key}: {value}\n")

        f.write("\n[OVERALL]\n")
        for key, value in overall.items():
            f.write(f"{key}: {value}\n")

        f.write(
            "\nNOTE: Extreme aspect ratio is a review flag, "
            "not proof of a wrong annotation.\n"
            "Empty label files may be valid background images.\n"
            "This audit checks label structure and geometry, "
            "not whether each box truly encloses a person.\n"
        )

    print("\nAUDIT COMPLETE")
    print("Reports saved here:")
    print(OUTPUT)
    print("\nSend me these two files first:")
    print("1. c2a_audit_summary.txt")
    print("2. c2a_label_issues.csv")


if __name__ == "__main__":
    main()
