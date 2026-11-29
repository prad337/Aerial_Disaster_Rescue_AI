
from pathlib import Path
import csv
import cv2
import math

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATASET = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3"
)

IMAGE_DIR = DATASET / "train" / "images"
LABEL_DIR = DATASET / "train" / "labels"

OUTPUT = ROOT / "datasets" / "c2a_hard_negative_candidates"
OUTPUT_IMAGES = OUTPUT / "images"
MANIFEST = OUTPUT / "crop_manifest.csv"

# ============================================================
# SETTINGS
# ============================================================

CROP_SIZE = 512
STRIDE = 256

# Expand person boxes before rejecting overlapping crops.
BOX_MARGIN = 64

# Limit crops generated from each original image.
MAX_CROPS_PER_IMAGE = 8

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def read_person_boxes(label_path, width, height):

    boxes = []

    if not label_path.exists():
        raise FileNotFoundError(
            f"Missing label file: {label_path}"
        )

    with label_path.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            parts = line.strip().split()

            if not parts:
                continue

            if len(parts) != 5:
                raise ValueError(
                    f"Invalid YOLO label in {label_path}, "
                    f"line {line_number}"
                )

            class_id = int(float(parts[0]))

            if class_id != 0:
                raise ValueError(
                    f"Unexpected class ID {class_id} in {label_path}"
                )

            xc, yc, bw, bh = map(float, parts[1:])

            x1 = (xc - bw / 2) * width
            y1 = (yc - bh / 2) * height
            x2 = (xc + bw / 2) * width
            y2 = (yc + bh / 2) * height

            boxes.append((x1, y1, x2, y2))

    return boxes


def overlaps_person(crop, boxes):

    cx1, cy1, cx2, cy2 = crop

    for x1, y1, x2, y2 in boxes:

        x1 -= BOX_MARGIN
        y1 -= BOX_MARGIN
        x2 += BOX_MARGIN
        y2 += BOX_MARGIN

        overlap = not (
            cx2 <= x1 or
            cx1 >= x2 or
            cy2 <= y1 or
            cy1 >= y2
        )

        if overlap:
            return True

    return False


def crop_positions(length):

    if length <= CROP_SIZE:
        return [0]

    positions = list(
        range(0, length - CROP_SIZE + 1, STRIDE)
    )

    final_position = length - CROP_SIZE

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def main():

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not LABEL_DIR.exists():
        raise FileNotFoundError(LABEL_DIR)

    OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )

    print("C2A training images:", len(image_files))
    print("Output:", OUTPUT_IMAGES)

    manifest_rows = []

    total_candidates = 0
    skipped_missing_labels = 0
    skipped_small_images = 0

    for index, image_path in enumerate(image_files, start=1):

        label_path = LABEL_DIR / f"{image_path.stem}.txt"

        if not label_path.exists():
            skipped_missing_labels += 1
            print("Missing label, skipping:", image_path.name)
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            print("Unreadable image, skipping:", image_path.name)
            continue

        height, width = image.shape[:2]

        if width < CROP_SIZE or height < CROP_SIZE:
            skipped_small_images += 1
            continue

        boxes = read_person_boxes(
            label_path,
            width,
            height
        )

        xs = crop_positions(width)
        ys = crop_positions(height)

        saved_for_image = 0

        for y in ys:

            for x in xs:

                if saved_for_image >= MAX_CROPS_PER_IMAGE:
                    break

                crop_box = (
                    x,
                    y,
                    x + CROP_SIZE,
                    y + CROP_SIZE
                )

                if overlaps_person(crop_box, boxes):
                    continue

                crop = image[
                    y:y + CROP_SIZE,
                    x:x + CROP_SIZE
                ]

                if crop.shape[:2] != (CROP_SIZE, CROP_SIZE):
                    continue

                crop_name = (
                    f"{image_path.stem}_x{x}_y{y}.jpg"
                )

                output_path = OUTPUT_IMAGES / crop_name

                if output_path.exists():
                    raise FileExistsError(
                        f"Output already exists: {output_path}\n"
                        "Use a fresh output folder before rerunning."
                    )

                if not cv2.imwrite(str(output_path), crop):
                    raise RuntimeError(
                        f"Could not save crop: {output_path}"
                    )

                manifest_rows.append({
                    "crop_filename": crop_name,
                    "source_image": image_path.name,
                    "x": x,
                    "y": y,
                    "crop_size": CROP_SIZE,
                    "manual_review": "PENDING"
                })

                saved_for_image += 1
                total_candidates += 1

            if saved_for_image >= MAX_CROPS_PER_IMAGE:
                break

        if index % 100 == 0:
            print(
                f"Processed {index}/{len(image_files)} images"
            )

    with MANIFEST.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "crop_filename",
                "source_image",
                "x",
                "y",
                "crop_size",
                "manual_review"
            ]
        )

        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n========== COMPLETE ==========")
    print("Source images:", len(image_files))
    print("Candidate crops:", total_candidates)
    print("Missing labels:", skipped_missing_labels)
    print("Images too small:", skipped_small_images)
    print("Manifest:", MANIFEST)
    print("Crops:", OUTPUT_IMAGES)
    print("\nAll crops are PENDING manual review.")
    print("No original dataset files were modified.")


if __name__ == "__main__":
    main()
