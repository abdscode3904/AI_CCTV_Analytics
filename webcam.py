import cv2
import os
import csv
import time

from datetime import datetime
from ultralytics import YOLO
# ==========================================
# AI CCTV Analytics
# Webcam Detection Engine
# Version 1.0
# ==========================================

MODEL_PATH = "models/yolov8n.pt"

CAMERA_INDEX = 0

CONFIDENCE = 0.50

LOG_INTERVAL = 5

WINDOW_NAME = "AI CCTV Analytics"

OUTPUT_FOLDER = "outputs"

LOG_FOLDER = "logs"
print("=" * 60)
print("AI CCTV Analytics")
print("Professional Webcam Detection")
print("=" * 60)

print("Loading YOLOv8 Model...")
model = YOLO(MODEL_PATH)

print("✅ YOLO Model Loaded Successfully")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

print("✅ Project folders ready")
# ==========================================
# Detection Log
# ==========================================

LOG_FILE = os.path.join(
    LOG_FOLDER,
    "detections.csv"
)

if not os.path.exists(LOG_FILE):

    with open(
        LOG_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "Date",
                "Time",
                "People Count",
                "Snapshot"
            ]
        )

print("✅ Detection log ready")
# ==========================================
# Open Webcam
# ==========================================

print("Opening Camera...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():

    print("❌ Cannot Open Camera")

    exit()

print("✅ Camera Connected")
# ==========================================
# Runtime Variables
# ==========================================

previous_time = 0

last_log_time = 0

print("✅ Initialization Complete")
# ==========================================
# Main Detection Loop
# ==========================================

print("Starting Detection...")

while True:

    success, frame = cap.read()

    if not success:

        print("❌ Failed to Read Camera Frame")

        break

    results = model(
        frame,
        classes=[0],
        conf=CONFIDENCE,
        verbose=False
    )

    annotated_frame = frame.copy()

    people_count = 0
# ==========================================
# Draw Detections
# ==========================================

    for box in results[0].boxes:

        people_count += 1

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        confidence = float(
            box.conf[0]
        )

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"Person {confidence*100:.1f}%"

        cv2.putText(
            annotated_frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )
# ==========================================
# Smart Event Logging + Snapshot
# ==========================================

    if people_count > 0:

        current_time = time.time()

        if current_time - last_log_time >= LOG_INTERVAL:

            now = datetime.now()

            date = now.strftime("%d-%m-%Y")
            current_clock = now.strftime("%H-%M-%S")

            snapshot_name = f"detection_{current_clock}.jpg"

            snapshot_path = os.path.join(
                OUTPUT_FOLDER,
                snapshot_name
            )

            cv2.imwrite(
                snapshot_path,
                annotated_frame
            )

            with open(
                LOG_FILE,
                "a",
                newline=""
            ) as file:

                writer = csv.writer(file)

                writer.writerow(
                    [
                        date,
                        current_clock,
                        people_count,
                        snapshot_name
                    ]
                )

            print(f"📸 Snapshot Saved : {snapshot_name}")

            last_log_time = current_time
# ==========================================
# FPS Calculation
# ==========================================

    current_time = time.time()

    fps = (
        1 / (current_time - previous_time)
        if previous_time != 0
        else 0
    )

    previous_time = current_time
# ==========================================
# Display Information
# ==========================================

    cv2.putText(
        annotated_frame,
        f"FPS : {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"People : {people_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )
# ==========================================
# Display Window
# ==========================================

    cv2.imshow(
        WINDOW_NAME,
        annotated_frame
    )
# ==========================================
# Exit on Q
# ==========================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        print("Closing Application...")

        break
# ==========================================
# Cleanup
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("========================================")
print("AI CCTV Analytics Closed Successfully")
print("========================================")
