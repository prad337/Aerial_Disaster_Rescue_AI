"""Summarize per-image inference timing from the C2A test-set evaluation CSV."""

import csv
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "evaluation" / "metrics" / "tiled_inference_512_test_per_image.csv"


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    index = round((len(ordered) - 1) * p)
    return ordered[index]


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Timing CSV not found: {CSV_PATH}")

    timings: dict[str, list[float]] = {"Full Image": [], "Tiled": []}

    with CSV_PATH.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            mode = row["mode"]
            if mode in timings:
                timings[mode].append(float(row["inference_seconds"]))

    print("\n========== INFERENCE TIMING RESULTS ==========")
    for mode, values in timings.items():
        if not values:
            raise RuntimeError(f"No timing data found for {mode}")
        print(f"\n{mode}")
        print(f"Images:  {len(values)}")
        print(f"Average: {statistics.mean(values) * 1000:.2f} ms/image")
        print(f"Median:  {statistics.median(values) * 1000:.2f} ms/image")
        print(f"P95:     {percentile(values, 0.95) * 1000:.2f} ms/image")
        print(f"Total:   {sum(values) / 60:.2f} minutes")

    full_avg = statistics.mean(timings["Full Image"])
    tiled_avg = statistics.mean(timings["Tiled"])
    print("\n========== COMPARISON ==========")
    print(f"Full image average: {full_avg * 1000:.2f} ms")
    print(f"Tiled average:      {tiled_avg * 1000:.2f} ms")
    print(f"Time overhead:      {((tiled_avg / full_avg) - 1) * 100:.2f}%")
    print(f"Slowdown factor:    {tiled_avg / full_avg:.2f}x")


if __name__ == "__main__":
    main()
