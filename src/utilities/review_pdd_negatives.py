
from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "pdd_hard_negative_candidates"
CROP_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "crop_manifest.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(CSV_PATH)

with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

approved = 0
skipped = 0

for row in rows:

    filename = row["crop_filename"]

    if row["manual_review"] == "APPROVED":
        approved += 1
        continue

    image_path = CROP_DIR / filename
    image = cv2.imread(str(image_path))

    if image is None:
        print("Cannot open:", filename)
        row["manual_review"] = "SKIP"
        skipped += 1
        continue

    display = cv2.resize(image, (640, 640))

    cv2.putText(
        display,
        f"{filename} | A=Approve S=Skip Q=Quit",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.imshow("PDD Negative Crop Review", display)

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key == ord("a"):
            row["manual_review"] = "APPROVED"
            approved += 1
            break

        elif key == ord("s"):
            row["manual_review"] = "SKIP"
            skipped += 1
            break

        elif key == ord("q"):
            cv2.destroyAllWindows()

            with CSV_PATH.open(
                "w", newline="", encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(
                    f, fieldnames=rows[0].keys()
                )
                writer.writeheader()
                writer.writerows(rows)

            print("\nReview paused and progress saved.")
            print("Approved:", approved)
            print("Skipped:", skipped)
            raise SystemExit

    cv2.destroyAllWindows()

# Save final progress
with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\n========== REVIEW COMPLETE ==========")
print("Approved:", approved)
print("Skipped:", skipped)
