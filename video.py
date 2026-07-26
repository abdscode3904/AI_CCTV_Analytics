import cv2
import os
import time

from ultralytics import YOLO
# ==========================================
# AI CCTV Analytics
# Video Detection Engine
# Version 1.0
# ==========================================

MODEL_PATH = "models/yolov8n.pt"

VIDEO_PATH = "uploads/sample.mp4"

OUTPUT_FOLDER = "outputs"

OUTPUT_VIDEO = "processed_video.mp4"

CONFIDENCE = 0.50

WINDOW_NAME = "Video Detection"
print("=" * 60)
print("AI CCTV Analytics")
print("Professional Video Detection")
print("=" * 60)

print("Loading YOLOv8 Model...")
model = YOLO(MODEL_PATH)

print("✅ YOLO Model Loaded")
os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

print("✅ Output Folder Ready")
if not os.path.exists(VIDEO_PATH):

    print("❌ Video Not Found")

    exit()

print("✅ Video Found")
# ==========================================
# Open Video
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():

    print("❌ Cannot Open Video")

    exit()

print("✅ Video Opened")
# ==========================================
# Video Information
# ==========================================

frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

fps = cap.get(
    cv2.CAP_PROP_FPS
)

print(f"Resolution : {frame_width} x {frame_height}")

print(f"FPS : {fps:.2f}")
# ==========================================
# Output Video
# ==========================================

output_path = os.path.join(
    OUTPUT_FOLDER,
    OUTPUT_VIDEO
)

writer = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (frame_width, frame_height)
)

print("✅ Video Writer Ready")
# ==========================================
# Runtime Variables
# ==========================================

previous_time = 0

frame_count = 0

print("Starting Detection...")
# ==========================================
# Main Detection Loop
# ==========================================

while True:

    success, frame = cap.read()

    if not success:

        break

    frame_count += 1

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
# FPS Counter
# ==========================================

    current_time = time.time()

    current_fps = (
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
        f"FPS : {int(current_fps)}",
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
# Save Frame
# ==========================================

    writer.write(
        annotated_frame
    )
# ==========================================
# Display Video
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

        print("Stopping Detection...")

        break
# ==========================================
# Cleanup
# ==========================================

cap.release()

writer.release()

cv2.destroyAllWindows()

print("=" * 60)
print("AI CCTV Analytics Closed Successfully")
print(f"Processed Video Saved : {output_path}")
print("=" * 60)

