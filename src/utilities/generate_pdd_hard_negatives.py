
from pathlib import Path
import csv
import cv2

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    ROOT / "Post-Disaster-Dataset-main"
    / "train" / "images"
)

LABEL_DIR = (
    ROOT / "Post-Disaster-Dataset-main"
    / "train" / "labels"
)

OUTPUT_DIR = ROOT / "datasets" / "pdd_hard_negative_candidates"
CROP_DIR = OUTPUT_DIR / "images"
CSV_PATH = OUTPUT_DIR / "crop_manifest.csv"

CROP_SIZE = 512
STRIDE = 256

# Extra distance around every annotated person box
MIN_MARGIN = 64
BOX_MARGIN_RATIO = 0.25

# Maximum candidate crops from one source image
MAX_CROPS_PER_IMAGE = 8

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ==================================================
# CREATE OUTPUT FOLDERS
# ==================================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

if not LABEL_DIR.exists():
    raise FileNotFoundError(f"Label folder not found: {LABEL_DIR}")

CROP_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# READ YOLO LABELS
# ==================================================

def read_boxes(label_path, image_width, image_height):

    boxes = []

    lines = label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    for line in lines:

        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError("Invalid YOLO annotation format")

        class_id, xc, yc, bw, bh = map(float, values)

        if bw <= 0 or bh <= 0:
            raise ValueError("Invalid bounding box dimensions")

        # Convert normalized YOLO coordinates to pixels
        x_center = xc * image_width
        y_center = yc * image_height

        box_width = bw * image_width
        box_height = bh * image_height

        x1 = x_center - box_width / 2
        y1 = y_center - box_height / 2
        x2 = x_center + box_width / 2
        y2 = y_center + box_height / 2

        # Expand box to create a safety margin
        margin = max(
            MIN_MARGIN,
            BOX_MARGIN_RATIO * max(box_width, box_height)
        )

        x1 = max(0, int(x1 - margin))
        y1 = max(0, int(y1 - margin))
        x2 = min(image_width, int(x2 + margin))
        y2 = min(image_height, int(y2 + margin))

        boxes.append((x1, y1, x2, y2))

    return boxes


# ==================================================
# GENERATE CROP WINDOWS
# ==================================================

def generate_windows(width, height):

    if width < CROP_SIZE or height < CROP_SIZE:
        return []

    x_positions = list(range(0, width - CROP_SIZE + 1, STRIDE))
    y_positions = list(range(0, height - CROP_SIZE + 1, STRIDE))

    # Always include the right and bottom edges
    if x_positions[-1] != width - CROP_SIZE:
        x_positions.append(width - CROP_SIZE)

    if y_positions[-1] != height - CROP_SIZE:
        y_positions.append(height - CROP_SIZE)

    windows = []

    for y in y_positions:
        for x in x_positions:

            windows.append((
                x,
                y,
                x + CROP_SIZE,
                y + CROP_SIZE
            ))

    return windows


# ==================================================
# CHECK IF CROP CONTAINS ANY EXPANDED PERSON BOX
# ==================================================

def is_safe_crop(crop_box, person_boxes):

    cx1, cy1, cx2, cy2 = crop_box

    for bx1, by1, bx2, by2 in person_boxes:

        intersects = (
            cx1 < bx2 and
            cx2 > bx1 and
            cy1 < by2 and
            cy2 > by1
        )

        if intersects:
            return False

    return True


# ==================================================
# PROCESS DATASET
# ==================================================

image_files = sorted(
    path for path in IMAGE_DIR.iterdir()
    if path.suffix.lower() in IMAGE_EXTENSIONS
)

manifest = []

missing_labels = 0
invalid_images = 0
invalid_labels = 0
small_images = 0
processed_images = 0
total_crops = 0

print("\n========== PDD HARD-NEGATIVE GENERATOR ==========")
print(f"Training images found: {len(image_files)}")

for image_index, image_path in enumerate(image_files, start=1):

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    # Never assume missing label means negative
    if not label_path.exists():
        missing_labels += 1
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        invalid_images += 1
        continue

    height, width = image.shape[:2]

    if width < CROP_SIZE or height < CROP_SIZE:
        small_images += 1
        continue

    try:
        person_boxes = read_boxes(
            label_path,
            width,
            height
        )
    except (ValueError, TypeError):
        invalid_labels += 1
        continue

    windows = generate_windows(width, height)

    saved_for_image = 0

    for x1, y1, x2, y2 in windows:

        if saved_for_image >= MAX_CROPS_PER_IMAGE:
            break

        crop_box = (x1, y1, x2, y2)

        if not is_safe_crop(crop_box, person_boxes):
            continue

        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        crop_name = (
            f"{image_path.stem}"
            f"_crop_{x1}_{y1}.jpg"
        )

        output_path = CROP_DIR / crop_name

        if not cv2.imwrite(str(output_path), crop):
            continue

        manifest.append({
            "crop_filename": crop_name,
            "source_image": image_path.name,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "crop_width": CROP_SIZE,
            "crop_height": CROP_SIZE,
            "manual_review": "PENDING"
        })

        saved_for_image += 1
        total_crops += 1

    processed_images += 1

    if image_index % 50 == 0:
        print(
            f"Processed {image_index}/{len(image_files)} "
            f"| Candidate crops: {total_crops}"
        )


# ==================================================
# SAVE MANIFEST
# ==================================================

with CSV_PATH.open(
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    fieldnames = [
        "crop_filename",
        "source_image",
        "x1", "y1", "x2", "y2",
        "crop_width",
        "crop_height",
        "manual_review"
    ]

    writer = csv.DictWriter(
        csv_file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(manifest)


# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n========== GENERATION COMPLETE ==========")

print(f"Images processed       : {processed_images}")
print(f"Missing labels skipped : {missing_labels}")
print(f"Invalid images skipped : {invalid_images}")
print(f"Invalid labels skipped : {invalid_labels}")
print(f"Small images skipped   : {small_images}")

print(f"\nCandidate crops created: {total_crops}")

print(f"\nCrop folder: {CROP_DIR}")
print(f"CSV report : {CSV_PATH}")

print("\nIMPORTANT:")
print("These are candidate background crops, NOT verified negatives.")
print("Manually inspect them before adding them to training.")
print("Original dataset images and labels were not modified.")
