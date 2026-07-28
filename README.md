# Site Safety AI — PPE Compliance Detection

Sistem deteksi kepatuhan Alat Pelindung Diri (APD) untuk area konstruksi menggunakan YOLOv8. Mendeteksi penggunaan helm, masker, dan rompi keselamatan secara real-time dari video/CCTV, dengan sistem alert berbasis object tracking per-individu.

## Fitur

- Deteksi 10 kelas: `Hardhat`, `NO-Hardhat`, `Mask`, `NO-Mask`, `Safety Vest`, `NO-Safety Vest`, `Person`, `Safety Cone`, `machinery`, `vehicle`
- Object tracking per-individu (ByteTrack) — alert dihitung per orang, bukan global per-frame
- Alert system dengan streak-frame filtering untuk mengurangi false positive
- Asosiasi pelanggaran ke individu menggunakan IoU (Intersection over Union)

## Tech Stack

- **Model:** YOLOv8n (Ultralytics), fine-tuned dari pretrained COCO weights
- **Dataset:** [Construction Site Safety](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety) (Roboflow Universe), 2801 images setelah augmentasi
- **Framework:** PyTorch (CUDA 12.1), OpenCV
- **Hardware training:** NVIDIA RTX 3070 (8GB VRAM)

## Hasil Evaluasi (100 epochs)

| Class          | mAP50-95 |
| -------------- | -------- |
| Hardhat        | 0.535    |
| Mask           | 0.668    |
| NO-Hardhat     | 0.363    |
| NO-Mask        | 0.360    |
| NO-Safety Vest | 0.471    |
| Safety Vest    | 0.590    |

mAP50-95 overall: 0.471 · mAP50 overall: 0.776

**Known limitation:** recall pada kelas pelanggaran (`NO-*`) masih di kisaran 0.53-0.65, akibat dataset imbalance (kondisi patuh APD lebih terwakili dibanding pelanggaran). Area improvement berikutnya: upgrade ke YOLOv8s, augmentasi data tambahan khusus kelas pelanggaran.

## Struktur Project

```
site-safety-ai/
├── scripts/
│   ├── 01_download_dataset.py   # Download dataset dari Roboflow
│   ├── 02_train.py              # Training YOLOv8
│   ├── 03_evaluate.py           # Evaluasi mAP per-class
│   ├── 04_inference.py          # Inference ke video/gambar
│   ├── 05_alert_system.py       # Alert berbasis streak-frame
│   └── 06_tracking_alert.py     # Alert dengan tracking per-individu (IoU-based)
├── configs/                     # Konfigurasi tambahan
├── dataset/                     # (gitignored) Dataset dari Roboflow
├── weights/                     # (gitignored) Model weights hasil training
└── outputs/                     # (gitignored) Hasil training & inference
```

## Setup

```bash
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
pip install ultralytics roboflow opencv-python

# Untuk GPU (CUDA 12.1)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Isi API key Roboflow di `scripts/01_download_dataset.py`, lalu:

```bash
cd scripts
python 01_download_dataset.py   # Download dataset
python 02_train.py              # Training model
python 06_tracking_alert.py     # Jalankan deteksi + alert
```

## Roadmap

- [ ] Live camera integration (DroidCam/IP Webcam)
- [ ] Upgrade ke YOLOv8s untuk akurasi lebih baik
- [ ] Dashboard/UI sederhana
- [ ] Deteksi gloves (belum ada di dataset saat ini)
