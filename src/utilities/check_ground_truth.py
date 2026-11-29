
from pathlib import Path
from PIL import Image, ImageDraw

IMAGE_DIR = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3\test\images"
)

LABEL = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3\test\labels\collapsed_building_image0005_2.txt"
)

# Find the image regardless of its extension
matches = list(IMAGE_DIR.glob("collapsed_building_image0005_2.*"))

if not matches:
    print("Image not found. Similar filenames:")
    for p in IMAGE_DIR.glob("*0005_2*"):
        print(p.name)
    raise FileNotFoundError("Could not find the matching test image.")

IMAGE = matches[0]

img = Image.open(IMAGE).convert("RGB")
draw = ImageDraw.Draw(img)

W, H = img.size

with open(LABEL, "r") as f:
    lines = f.readlines()

for i, line in enumerate(lines, start=1):
    cls, xc, yc, bw, bh = map(float, line.split())

    x1 = int((xc - bw / 2) * W)
    y1 = int((yc - bh / 2) * H)
    x2 = int((xc + bw / 2) * W)
    y2 = int((yc + bh / 2) * H)

    draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
    draw.text((x1, max(0, y1 - 12)), str(i), fill="yellow")

output = Path("ground_truth_overlay.jpg")
img.save(output)

print("Original image:", IMAGE.name)
print("Image dimensions:", W, "x", H)
print("Ground-truth annotations:", len(lines))
print("Saved overlay:", output.resolve())
