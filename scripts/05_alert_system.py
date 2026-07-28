"""
Deteksi PPE + logic alert.
Alert cuma trigger kalau kondisi pelanggaran (NO-Hardhat / NO-Mask /
NO-Safety Vest) muncul beberapa frame berturut-turut, biar gak spam
alert dari 1 frame yang kebetulan miss-detect atau oklusi sesaat.
"""

import cv2
from ultralytics import YOLO
from datetime import datetime

MODEL_PATH = "runs/outputs/ppe_train_100ep/weights/best.pt"
VIDEO_PATH = "../dataset/test_video.mp4"   # ganti sesuai video yang mau ditest
CONF_THRESHOLD = 0.4                  # dinaikkan dari 0.25 biar alert lebih reliable, bukan noise
ALERT_STREAK_FRAMES = 10              # jumlah frame berturut-turut sebelum alert trigger
OUTPUT_VIDEO = "../outputs/alert_result.mp4"
LOG_FILE = "../outputs/alert_log.txt"

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}

def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    streak_counters = {cls: 0 for cls in VIOLATION_CLASSES}
    alert_already_fired = {cls: False for cls in VIOLATION_CLASSES}

    log_lines = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        results = model.predict(frame, conf=CONF_THRESHOLD, verbose=False)
        result = results[0]

        detected_classes = set()
        for box in result.boxes:
            cls_name = model.names[int(box.cls[0])]
            detected_classes.add(cls_name)

        for violation in VIOLATION_CLASSES:
            if violation in detected_classes:
                streak_counters[violation] += 1
            else:
                streak_counters[violation] = 0
                alert_already_fired[violation] = False

            if streak_counters[violation] >= ALERT_STREAK_FRAMES and not alert_already_fired[violation]:
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                video_time_sec = frame_idx / fps
                log_line = f"[{timestamp}] ALERT: {violation} terdeteksi {ALERT_STREAK_FRAMES}+ frame berturut-turut (video time: {video_time_sec:.1f}s, frame: {frame_idx})"
                print(log_line)
                log_lines.append(log_line)
                alert_already_fired[violation] = True

        annotated_frame = result.plot()

        y_offset = 30
        for violation in VIOLATION_CLASSES:
            if alert_already_fired[violation]:
                cv2.putText(
                    annotated_frame, f"ALERT: {violation}",
                    (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 0, 255), 2
                )
                y_offset += 30

        writer.write(annotated_frame)

    cap.release()
    writer.release()

    with open(LOG_FILE, "w") as f:
        f.write("\n".join(log_lines))

    print(f"\nSelesai. Total {len(log_lines)} alert tercatat.")
    print(f"Video hasil: {OUTPUT_VIDEO}")
    print(f"Log alert: {LOG_FILE}")

if __name__ == "__main__":
    main()