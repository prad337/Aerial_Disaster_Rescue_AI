

from pathlib import Path

root = Path("dataset/70_percent")
splits = ["70_percent_train", "70_percent_val", "70_percent_test"]
image_exts = {".jpg", ".jpeg", ".png"}

for split in splits:
    images_dir = root / split / "images"
    labels_dir = root / split / "labels"

    images = [p for p in images_dir.iterdir()
              if p.suffix.lower() in image_exts]
    missing_labels = []
    invalid_labels = []

    for img in images:
        label = labels_dir / f"{img.stem}.txt"

        if not label.exists():
            missing_labels.append(img.name)
            continue

        for line_no, line in enumerate(
            label.read_text(encoding="utf-8").splitlines(), start=1
        ):
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError("expected 5 values")

                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if class_id != 0 or not (
                    0 <= x <= 1 and 0 <= y <= 1
                    and 0 < w <= 1 and 0 < h <= 1
                ):
                    raise ValueError("invalid class or coordinates")
            except ValueError:
                invalid_labels.append(f"{label.name}:{line_no}")

    print(f"\n{split}")
    print("Images:", len(images))
    print("Images missing labels:", len(missing_labels))
    print("Invalid label lines:", len(invalid_labels))
    if missing_labels:
        print("Examples missing:", missing_labels[:5])
    if invalid_labels:
        print("Examples invalid:", invalid_labels[:5])
