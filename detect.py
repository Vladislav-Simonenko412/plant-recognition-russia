from ultralytics import YOLO
import argparse

def recognize_plant(image_file):
    model = YOLO('models/plants/experiment_1/weights/best.pt')
    output = model(image_file)
    output[0].save('recognized_result.jpg')
    print("Result saved to recognized_result.jpg")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='Path to image file')
    args = parser.parse_args()
    recognize_plant(args.image)