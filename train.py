from ultralytics import YOLO
import yaml

def main():
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    model = YOLO("yolov8m.pt")
    model.train(
        data="dataset.yaml",
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        imgsz=cfg["imgsz"],
        device="cpu",
        project="models",
        name="plant_vlad"
    )

if __name__ == "__main__":
    main()