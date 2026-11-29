
from ultralytics import YOLO
from pathlib import Path

model_path = Path(
    r"C:\Users\PRADEEP\runs\detect\results\training"
    r"\person_baseline-3\weights\best.pt"
)

model = YOLO(str(model_path))

image_path = (
     r".\dataset\70_percent\70_percent_test\images\307_frame00770.jpg"
)

results = model.predict(
    source=image_path,
    save=True,
    conf=0.25,
    project=r".\results",
    name="trained_test",
    exist_ok = True
)

print("Trained model test completed!")
print("Check the results/trained_test folder.")
