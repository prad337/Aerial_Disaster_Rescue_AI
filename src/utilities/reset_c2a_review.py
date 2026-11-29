
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "datasets" /
    "c2a_hard_negative_candidates" /
    "crop_manifest.csv"
)

with MANIFEST.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for row in rows:
    row["manual_review"] = "PENDING"

with MANIFEST.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Review statuses reset.")
print("Total crops:", len(rows))
print("Pending:", len(rows))
