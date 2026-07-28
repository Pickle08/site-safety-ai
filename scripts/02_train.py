"""
Training YOLOv8 buat PPE detection.
"""

from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    results = model.train(
        data="../dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        project="../outputs",
        name="ppe_train_100ep",
    )

    print("Training selesai. Cek outputs/ppe_train/weights/best.pt")

if __name__ == "__main__":
    main()