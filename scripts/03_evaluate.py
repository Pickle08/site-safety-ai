"""
Evaluasi model: cek mAP overall dan per-class.
Penting buat lihat apakah class 'NO-Hardhat' / 'NO-Safety Vest'
akurasinya jelek (biasanya undersampled di dataset publik).
"""

from ultralytics import YOLO

def main():
    model = YOLO("runs/outputs/ppe_train_100ep/weights/best.pt")

    metrics = model.val(data="../dataset/data.yaml")

    print("mAP50-95 (overall):", metrics.box.map)
    print("mAP50 (overall):", metrics.box.map50)
    print("\nPer-class mAP50-95:")
    for i, class_name in model.names.items():
        print(f"  {class_name}: {metrics.box.maps[i]:.3f}")

if __name__ == "__main__":
    main()