
from pathlib import Path
import numpy as np

LABEL_DIR = Path(
    r"C:\Users\PRADEEP\Documents\dataset\C2A_Dataset\new_dataset3\test\labels"
)

def load_boxes(filename):
    data = np.loadtxt(LABEL_DIR / filename)
    data = np.atleast_2d(data)

    boxes = []
    for cls, xc, yc, w, h in data:
        x1 = xc - w / 2
        y1 = yc - h / 2
        x2 = xc + w / 2
        y2 = yc + h / 2
        boxes.append([x1, y1, x2, y2])

    return np.array(boxes)

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    union = area_a + area_b - inter
    return inter / union if union > 0 else 0

a = load_boxes("collapsed_building_image0005_2.txt")
b = load_boxes("collapsed_building_image0005_4.txt")

matrix = np.array([[iou(x, y) for y in b] for x in a])

for threshold in [0.3, 0.5, 0.7, 0.9]:
    matches = sum(matrix.max(axis=1) >= threshold)
    print(f"IoU >= {threshold}: {matches}/{len(a)} boxes from _2 match _4")

print("\nBest matches for each _2 annotation:")
for i, row in enumerate(matrix):
    j = int(np.argmax(row))
    print(f"Box {i+1:02}: _4 Box {j+1:02}, IoU={row[j]:.3f}")
