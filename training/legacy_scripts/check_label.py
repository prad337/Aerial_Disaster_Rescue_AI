
from pathlib import Path
from PIL import Image, ImageDraw

root = Path("dataset/70_percent/70_percent_train")
image_path = root / "images" / "307_frame00761.jpg"
label_path = root / "labels" / "307_frame00761.txt"

image = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(image)
width, height = image.size

for line in label_path.read_text().splitlines():
    parts = line.split()
    class_id = int(parts[0])
    x, y, w, h = map(float, parts[1:])

    left = (x - w / 2) * width
    top = (y - h / 2) * height
    right = (x + w / 2) * width
    bottom = (y + h / 2) * height

    draw.rectangle((left, top, right, bottom), outline="red", width=3)
    draw.text((left, max(0, top - 18)), f"class {class_id}", fill="red")

output = Path("results/label_check.jpg")
output.parent.mkdir(parents=True, exist_ok=True)
image.save(output)
print(f"Saved visual check to: {output}")
