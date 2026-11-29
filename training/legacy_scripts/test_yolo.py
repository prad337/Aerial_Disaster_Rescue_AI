
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# Test the model on an online sample image
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True,
    conf=0.25
)

print("Detection test completed!")
print("Check the runs/detect folder for the result.")
