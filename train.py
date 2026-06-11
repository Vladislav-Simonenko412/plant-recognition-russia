from ultralytics import YOLO

def start_training():
    model = YOLO('yolov8s.pt')
    model.train(
        data='plants.yaml',
        epochs=120,
        imgsz=640,
        batch=6,
        device='cpu',
        patience=20,
        project='models/plants',
        name='experiment_1'
    )
    print("Training completed!")

if __name__ == '__main__':
    start_training()