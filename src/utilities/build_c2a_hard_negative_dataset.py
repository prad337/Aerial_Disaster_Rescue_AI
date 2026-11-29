
from pathlib import Path
import csv
import shutil
import yaml

ROOT = Path(__file__).resolve().parents[2]

SOURCE = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3"
)

CANDIDATES = ROOT / "datasets" / "c2a_hard_negative_candidates"
MANIFEST = CANDIDATES / "crop_manifest.csv"

OUTPUT = ROOT / "datasets" / "c2a_hard_negative_yolo"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def copy_split(source_images, source_labels, dest_images, dest_labels):
    dest_images.mkdir(parents=True, exist_ok=True)
    dest_labels.mkdir(parents=True, exist_ok=True)

    images = sorted(
        p for p in source_images.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    for image in images:
        label = source_labels / f"{image.stem}.txt"

        if not label.exists():
            raise FileNotFoundError(f"Missing label: {label}")

        shutil.copy2(image, dest_images / image.name)
        shutil.copy2(label, dest_labels / label.name)

    return len(images)


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    if OUTPUT.exists():
        raise FileExistsError(
            f"\nOutput already exists:\n{OUTPUT}\n"
            "Do not overwrite it. Rename or remove it only after checking its contents."
        )

    with MANIFEST.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    approved = [
        row for row in rows
        if row.get("manual_review", "").strip().upper() == "APPROVED"
    ]

    pending = [
        row for row in rows
        if row.get("manual_review", "").strip().upper() == "PENDING"
    ]

    skipped = [
        row for row in rows
        if row.get("manual_review", "").strip().upper() == "SKIP"
    ]

    print("Approved crops:", len(approved))
    print("Skipped crops:", len(skipped))
    print("Pending crops:", len(pending))

    if len(approved) != 413:
        raise ValueError(
            f"Expected 413 approved crops, found {len(approved)}. "
            "Check the review CSV before building."
        )

    if pending:
        raise ValueError(
            "Some crops are still pending. Finish reviewing before training."
        )

    # Validate every approved crop exists before copying anything.
    for row in approved:
        crop_path = CANDIDATES / "images" / row["crop_filename"]

        if not crop_path.is_file():
            raise FileNotFoundError(crop_path)

    # Create independent training dataset.
    train_images = OUTPUT / "train" / "images"
    train_labels = OUTPUT / "train" / "labels"

    val_images = OUTPUT / "val" / "images"
    val_labels = OUTPUT / "val" / "labels"

    print("\nCopying original C2A training data...")

    original_train_count = copy_split(
        SOURCE / "train" / "images",
        SOURCE / "train" / "labels",
        train_images,
        train_labels
    )

    print("Original training images copied:", original_train_count)

    # Add approved background crops with empty YOLO labels.
    for row in approved:
        filename = row["crop_filename"]
        source_crop = CANDIDATES / "images" / filename

        destination_image = train_images / filename
        destination_label = train_labels / f"{Path(filename).stem}.txt"

        if destination_image.exists() or destination_label.exists():
            raise FileExistsError(
                f"Crop filename collision: {filename}"
            )

        shutil.copy2(source_crop, destination_image)

        # Empty YOLO label means no person annotations in this crop.
        destination_label.write_text("", encoding="utf-8")

    print("Approved background crops added:", len(approved))

    print("\nCopying original C2A validation data...")

    original_val_count = copy_split(
        SOURCE / "val" / "images",
        SOURCE / "val" / "labels",
        val_images,
        val_labels
    )

    print("Validation images copied:", original_val_count)

    # Create dataset YAML.
    yaml_path = OUTPUT / "c2a_hard_negative.yaml"

    config = {
        "path": OUTPUT.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "names": {
            0: "person"
        }
    }

    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    print("\n========== DATASET BUILD COMPLETE ==========")
    print("Original training images:", original_train_count)
    print("Approved negative crops:", len(approved))
    print("Total training images:", original_train_count + len(approved))
    print("Validation images:", original_val_count)
    print("Dataset YAML:", yaml_path)
    print("\nOriginal C2A dataset was not modified.")


if __name__ == "__main__":
    main()
