
from pathlib import Path
import csv
import cv2

ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = ROOT / "datasets" / "c2a_hard_negative_candidates" / "images"
MANIFEST = ROOT / "datasets" / "c2a_hard_negative_candidates" / "crop_manifest.csv"

WINDOW = "C2A Hard Negative Review"


def save_rows(rows):
    temp = MANIFEST.with_name("crop_manifest_temp.csv")

    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(MANIFEST)


def main():

    with MANIFEST.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No crops found.")
        return

    index = 0
    total = len(rows)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    print("\n========== KEYBOARD CONTROLS ==========")
    print("A          = Approve (background only)")
    print("S          = Skip / contains person / uncertain")
    print("RIGHT      = Next image (no decision)")
    print("LEFT       = Previous image (no decision)")
    print("Q / ESC    = Quit")
    print("=======================================\n")

    while True:

        row = rows[index]
        image_path = IMAGE_DIR / row["crop_filename"]

        image = cv2.imread(str(image_path))

        if image is None:
            print("Cannot read:", image_path)
            break

        height, width = image.shape[:2]
        scale = min(1100 / width, 750 / height, 1.0)

        display = cv2.resize(
            image,
            (int(width * scale), int(height * scale))
        )

        approved = sum(
            r["manual_review"] == "APPROVED" for r in rows
        )
        skipped = sum(
            r["manual_review"] == "SKIP" for r in rows
        )
        pending = sum(
            r["manual_review"] == "PENDING" for r in rows
        )

        status = row["manual_review"]

        cv2.putText(
            display,
            f"Image {index + 1}/{total} | {status}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display,
            f"Approved: {approved} | Skipped: {skipped} | Pending: {pending}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

        cv2.imshow(WINDOW, display)

        key = cv2.waitKeyEx(0)

        # Quit
        if key in (ord("q"), ord("Q"), 27):
            break

        # Approve
        elif key in (ord("a"), ord("A")):

            rows[index]["manual_review"] = "APPROVED"
            save_rows(rows)

            print("APPROVED:", row["crop_filename"])

            if index < total - 1:
                index += 1

        # Skip
        elif key in (ord("s"), ord("S")):

            rows[index]["manual_review"] = "SKIP"
            save_rows(rows)

            print("SKIPPED:", row["crop_filename"])

            if index < total - 1:
                index += 1

        # Next image - does NOT change status
        elif key in (2555904, 65363):

            if index < total - 1:
                index += 1

        # Previous image - does NOT change status
        elif key in (2424832, 65361):

            if index > 0:
                index -= 1

    cv2.destroyAllWindows()

    approved = sum(r["manual_review"] == "APPROVED" for r in rows)
    skipped = sum(r["manual_review"] == "SKIP" for r in rows)
    pending = sum(r["manual_review"] == "PENDING" for r in rows)

    print("\n========== REVIEW SUMMARY ==========")
    print("Approved:", approved)
    print("Skipped:", skipped)
    print("Pending:", pending)
    print("Total:", total)
    print("Progress saved in:", MANIFEST)


if __name__ == "__main__":
    main()
