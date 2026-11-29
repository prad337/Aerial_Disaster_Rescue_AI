
from pathlib import Path
import shutil

PROJECT = Path(__file__).resolve().parent
SOURCE_IMAGES = PROJECT / "external_test" / "images"
SOURCE_LABELS = PROJECT / "external_test" / "labels"
OUTPUT = PROJECT / "external_eval"

image_extensions = {".jpg", ".jpeg", ".png"}
copied = 0

for image in SOURCE_IMAGES.rglob("*"):
    if not image.is_file() or image.suffix.lower() not in image_extensions:
        continue

    category = image.parent.name
    label = SOURCE_LABELS / category / f"{image.stem}.txt"

    if not label.exists():
        continue

    relative_folder = image.parent.relative_to(SOURCE_IMAGES)
    image_dest = OUTPUT / "images" / relative_folder / image.name
    label_dest = OUTPUT / "labels" / relative_folder / label.name

    image_dest.parent.mkdir(parents=True, exist_ok=True)
    label_dest.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(image, image_dest)
    shutil.copy2(label, label_dest)
    copied += 1

print(f"External evaluation images prepared: {copied}")
print(f"Location: {OUTPUT}")
