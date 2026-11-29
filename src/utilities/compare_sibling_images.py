
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw
import numpy as np

ROOT = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3\test"
)

names = [
    "collapsed_building_image0005_2",
    "collapsed_building_image0005_4"
]

images = [
    Image.open(ROOT / "images" / f"{name}.png").convert("RGB")
    for name in names
]

labels = [
    (ROOT / "labels" / f"{name}.txt").read_text().strip().splitlines()
    for name in names
]

print("IMAGE DIMENSIONS:")
for name, img in zip(names, images):
    print(name, img.size)

print("\nANNOTATION COUNTS:")
for name, lab in zip(names, labels):
    print(name, len(lab))

print("\nLABEL CONTENT COMPARISON:")
print("Identical labels:", labels[0] == labels[1])

# Visual difference image
a = np.array(images[0]).astype(np.int16)
b = np.array(images[1]).astype(np.int16)

diff = np.abs(a - b)
print("\nMEAN PIXEL DIFFERENCE:", round(float(diff.mean()), 3))
print("PIXELS WITH DIFFERENCES:", round(float(np.any(diff > 10, axis=2).mean() * 100), 2), "%")

diff_img = Image.fromarray(np.uint8(np.clip(diff * 4, 0, 255)))
diff_img.save("sibling_difference.png")

# Ground truth overlay for both images
for name, img, lab in zip(names, images, labels):
    draw = ImageDraw.Draw(img)
    w, h = img.size

    for i, line in enumerate(lab, 1):
        cls, xc, yc, bw, bh = map(float, line.split())

        x1 = int((xc - bw / 2) * w)
        y1 = int((yc - bh / 2) * h)
        x2 = int((xc + bw / 2) * w)
        y2 = int((yc + bh / 2) * h)

        draw.rectangle((x1, y1, x2, y2), outline="lime", width=2)
        draw.text((x1, max(0, y1 - 12)), str(i), fill="yellow")

    output = f"{name}_overlay.jpg"
    img.save(output)
    print("Saved:", output)

print("Saved: sibling_difference.png")
