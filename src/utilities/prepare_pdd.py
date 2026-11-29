
from pathlib import Path
import random
import shutil

SOURCE = Path(
    r".\Post-Disaster-Dataset-main\879real survivor"
)
DEST = Path(
    r".\pdd_yolo"
)

random.seed(42)

images_dir = SOURCE / "images"
labels_dir = SOURCE / "labels"

images = sorted(
    p for p in images_dir.iterdir()
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)

# Keep only images with a matching YOLO label file
pairs = [(img, labels_dir / f"{img.stem}.txt")
         for img in images
         if (labels_dir / f"{img.stem}.txt").is_file()]

if len(pairs) < 2:
    raise RuntimeError("Not enough image-label pairs found. Check the source folders.")

random.shuffle(pairs)
val_count = max(1, round(len(pairs) * 0.2))
val_pairs = pairs[:val_count]
train_pairs = pairs[val_count:]

for split, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
    out_images = DEST / "images" / split
    out_labels = DEST / "labels" / split
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    for img, label in split_pairs:
        shutil.copy2(img, out_images / img.name)
        shutil.copy2(label, out_labels / label.name)

print("Dataset prepared successfully.")
print("Training pairs:", len(train_pairs))
print("Validation pairs:", len(val_pairs))
print("Output folder:", DEST)
