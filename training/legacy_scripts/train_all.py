
from pathlib import Path
from ultralytics import YOLO

def main():
    PROJECT = Path(__file__).resolve().parent

    model = YOLO(str(PROJECT / "yolo11n.pt"))

    model.train(
        data=str(PROJECT / "pdd.yaml"),
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        project=str(PROJECT / "training"),
        name="disaster_rescue_v2",
        exist_ok=False,
        plots=True
    )

if __name__ == "__main__":
    main()
