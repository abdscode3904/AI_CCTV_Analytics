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

OUTPUT_FOLDER = "outputs"

CONFIDENCE = 0.35

WINDOW_NAME = "Video Detection"
# ==========================================
# Load YOLO Model
# ==========================================

print("=" * 60)
print("AI CCTV Analytics")
print("Professional Video Detection")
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
# Get Video Path
# ==========================================

print()

VIDEO_PATH = input("Enter Video Path : ").strip()

print()

if not os.path.exists(VIDEO_PATH):
    print("❌ Video Not Found")
    exit()

print("✅ Video Found")

video_name = os.path.basename(VIDEO_PATH)

name, extension = os.path.splitext(video_name)

OUTPUT_VIDEO = f"{name}_detected{extension}"
# ==========================================
# Open Video
# ==========================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Failed To Open Video")
    exit()

print("✅ Video Opened Successfully")

# ==========================================
# Video Information
# ==========================================

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

print(f"Resolution : {frame_width} x {frame_height}")
print(f"FPS        : {fps:.2f}")

# ==========================================
# Prepare Output Video
# ==========================================

output_path = os.path.join(
    OUTPUT_FOLDER,
    OUTPUT_VIDEO
)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (frame_width, frame_height)
)

print("✅ Output Video Ready")
# ==========================================
# Runtime Variables
# ==========================================

previous_time = 0

frame_count = 0

print()
print("Starting Video Processing...")
print()

# ==========================================
# Main Detection Loop
# ==========================================

while True:

    success, frame = cap.read()

    if not success:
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

print()
print("=" * 60)
print("Video Processing Completed Successfully")
print("=" * 60)
print(f"📁 Output Saved : {output_path}")
print("=" * 60)
