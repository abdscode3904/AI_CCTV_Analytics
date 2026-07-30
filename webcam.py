import cv2
import os
import time

from ultralytics import YOLO

# ==========================================
# AI CCTV Analytics
# Webcam Detection Engine
# Version 1.0
# ==========================================

MODEL_PATH = "models/yolov8n.pt"

OUTPUT_FOLDER = "outputs"

CONFIDENCE = 0.35

WINDOW_NAME = "AI CCTV Analytics"
# ==========================================
# Load YOLO Model
# ==========================================

print("=" * 60)
print("AI CCTV Analytics")
print("Professional Webcam Detection")
print("=" * 60)

print("Loading YOLOv8 Model...")

try:
    model = YOLO(MODEL_PATH)
    print("✅ YOLO Model Loaded Successfully")
except Exception as e:
    print("❌ Failed To Load YOLO Model")
    print(e)
    exit()

# ==========================================
# Create Output Folder
# ==========================================

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

print("✅ Output Folder Ready")

# ==========================================
# Select Camera
# ==========================================

CAMERA_INDEX = int(
    input("Enter Camera Index (0/1): ")
)

print()
# ==========================================
# Open Webcam
# ==========================================

print("Opening Camera...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print("❌ Failed To Open Camera")
    exit()

print("✅ Camera Connected Successfully")

# ==========================================
# Camera Information
# ==========================================

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

print(f"Resolution : {frame_width} x {frame_height}")
print(f"FPS        : {fps:.2f}")

# ==========================================
# Runtime Variables
# ==========================================

previous_time = 0

frame_count = 0

print()
print("Starting Live Detection...")
print()
# ==========================================
# Main Detection Loop
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
        print("❌ Failed To Read Camera Frame")
        break

    frame_count += 1

# ==========================================
# Run YOLO Detection
# ==========================================

    results = model(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )

    annotated_frame = frame.copy()

    object_count = 0

    detected_objects = {}
    
# ==========================================
# Process Detections
# ==========================================

    for box in results[0].boxes:

        object_count += 1

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        confidence = float(
            box.conf[0]
        )

        class_id = int(
            box.cls[0]
        )

        class_name = model.names[class_id]

        if class_name in detected_objects:
            detected_objects[class_name] += 1
        else:
            detected_objects[class_name] = 1

# ==========================================
# Draw Bounding Box
# ==========================================

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

# ==========================================
# Draw Label
# ==========================================

        label = f"{class_name} {confidence*100:.1f}%"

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
        f"Objects : {object_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

# ==========================================
# Display Webcam
# ==========================================

    cv2.imshow(
        WINDOW_NAME,
        annotated_frame
    )

# ==========================================
# Exit on Q
# ==========================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Closing Application...")
        break

# ==========================================
# Cleanup
# ==========================================

cap.release()

cv2.destroyAllWindows()

print()
print("=" * 60)
print("AI CCTV Analytics Closed Successfully")
print("=" * 60)
