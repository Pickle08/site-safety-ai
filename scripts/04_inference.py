"""
Jalankan deteksi PPE pada video/gambar test.
"""

from ultralytics import YOLO

MODEL_PATH = "runs/outputs/ppe_train_100ep/weights/best.pt"
VIDEO_PATH = "../dataset/test2.mp4"
CONF_THRESHOLD = 0.25

def main():
    model = YOLO(MODEL_PATH)

    results = model.predict(
        source=VIDEO_PATH,
        conf=CONF_THRESHOLD,
        save=True,
        show=True,          # <- tambahan ini buat live preview
        project="../outputs",
        name="inference_result",
    )

    print("Hasil inference tersimpan di ../outputs/inference_result/")

if __name__ == "__main__":
    main()