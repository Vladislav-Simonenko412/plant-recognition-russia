from ultralytics import YOLO
import sys

model = YOLO("models/plant_vlad/weights/best.pt")

img = sys.argv[1]
results = model(img)
results[0].save("result.jpg")
print("Saved result.jpg")