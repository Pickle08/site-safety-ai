"""
Deteksi PPE + tracking per-individu.
Tiap orang dapat ID persisten (ByteTrack bawaan ultralytics), alert
pelanggaran APD dihitung per-ID, bukan global — jadi lebih akurat,
gak spam alert campur aduk antar orang berbeda.
"""

import cv2
import os
from ultralytics import YOLO
from datetime import datetime

MODEL_PATH = "runs/outputs/ppe_train_100ep/weights/best.pt"
VIDEO_PATH = "../dataset/test2.mp4"
CONF_THRESHOLD = 0.4
ALERT_STREAK_FRAMES = 30
OUTPUT_VIDEO = "../outputs/tracking_alert_result.mp4"
LOG_FILE = "../outputs/tracking_alert_log.txt"

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
PERSON_CLASS = "Person"

MIN_PERSON_AREA_RATIO = 0.01
MIN_IOU_FOR_ASSOCIATION = 0.15

def box_area(xyxy):
    x1, y1, x2, y2 = xyxy
    return max(0, x2 - x1) * max(0, y2 - y1)

def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    if inter_area == 0:
        return 0.0

    area_a = box_area(box_a)
    area_b = box_area(box_b)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0

def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video tidak ditemukan: {VIDEO_PATH}")
    
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {VIDEO_PATH}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_area = width * height
    min_person_area = frame_area * MIN_PERSON_AREA_RATIO

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # streak_per_id[track_id][violation_class] = jumlah frame berturut-turut
    streak_per_id = {}
    fired_per_id = {}

    log_lines = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # persist=True: model inget track ID antar frame dalam 1 video
        results = model.track(frame, conf=CONF_THRESHOLD, persist=True, verbose=False)
        result = results[0]

        persons = []      # list of (track_id, xyxy)
        violations = []   # list of (class_name, xyxy)

        if result.boxes.id is not None:
            for box, track_id in zip(result.boxes, result.boxes.id):
                cls_name = model.names[int(box.cls[0])]
                xyxy = box.xyxy[0].tolist()
                tid = int(track_id)

                if cls_name == PERSON_CLASS:
                    if box_area(xyxy) >= min_person_area:
                        persons.append((tid, xyxy))
                elif cls_name in VIOLATION_CLASSES:
                    violations.append((cls_name, xyxy))

        # Asosiasikan tiap deteksi pelanggaran ke person ID terdekat
        # (cek apakah center box pelanggaran ada di dalam box person)
        active_violations_this_frame = {}  # tid -> set of violation classes
        for cls_name, v_xyxy in violations:
            best_tid = None
            best_iou = 0.0
            for tid, p_xyxy in persons:
                iou = compute_iou(v_xyxy, p_xyxy)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is not None and best_iou >= MIN_IOU_FOR_ASSOCIATION:
                active_violations_this_frame.setdefault(best_tid, set()).add(cls_name)

        # Update streak counter per ID
        for tid, _ in persons:
            if tid not in streak_per_id:
                streak_per_id[tid] = {v: 0 for v in VIOLATION_CLASSES}
                fired_per_id[tid] = {v: False for v in VIOLATION_CLASSES}

            active = active_violations_this_frame.get(tid, set())
            for violation in VIOLATION_CLASSES:
                if violation in active:
                    streak_per_id[tid][violation] += 1
                else:
                    streak_per_id[tid][violation] = 0
                    fired_per_id[tid][violation] = False

                if (streak_per_id[tid][violation] >= ALERT_STREAK_FRAMES
                        and not fired_per_id[tid][violation]):
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    video_time_sec = frame_idx / fps
                    log_line = (f"[{timestamp}] ALERT: Person ID#{tid} - {violation} "
                                f"({ALERT_STREAK_FRAMES}+ frame berturut-turut, "
                                f"video time: {video_time_sec:.1f}s, frame: {frame_idx})")
                    print(log_line)
                    log_lines.append(log_line)
                    fired_per_id[tid][violation] = True

        annotated_frame = result.plot()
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