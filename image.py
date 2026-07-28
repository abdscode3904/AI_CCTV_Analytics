import cv2
import os

from ultralytics import YOLO
# ==========================================
# AI CCTV Analytics
# Image Detection Engine
# Version 1.0
# ==========================================

MODEL_PATH = "models/yolov8n.pt"

print()

IMAGE_PATH = input("Enter Image Path : ").strip()

print()

OUTPUT_FOLDER = "outputs"

image_name = os.path.basename(IMAGE_PATH)

name, extension = os.path.splitext(image_name)

OUTPUT_IMAGE = f"{name}_detected{extension}"

CONFIDENCE = 0.30

WINDOW_NAME = "Image Detection"
print("=" * 60)
print("AI CCTV Analytics")
print("Professional Image Detection")
print("=" * 60)

print("Loading YOLOv8 Model...")
model = YOLO(MODEL_PATH)

print("✅ YOLO Model Loaded")
os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

print("✅ Output Folder Ready")
if not os.path.exists(IMAGE_PATH):

    print("❌ Image Not Found")

    exit()

print("✅ Image Found")
# ==========================================
# Read Image
# ==========================================

image = cv2.imread(IMAGE_PATH)

if image is None:

    print("❌ Cannot Read Image")

    exit()

print("✅ Image Loaded")
# ==========================================
# Run Detection
# ==========================================

results = model(
    image,
    conf=CONFIDENCE,
    verbose=False
)
print("✅ Detection Complete")
# ==========================================
# Prepare Output Image
# ==========================================

annotated_image = image.copy()

object_count = 0

detected_objects = {}
# ==========================================
# Draw Detections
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

    cv2.rectangle(
        annotated_image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    label = f"{class_name} {confidence*100:.1f}%"

    cv2.putText(
        annotated_image,
        label,
        (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

# ==========================================
# Display Detection Summary
# ==========================================

print()
print("=" * 40)
print("Detection Summary")
print("=" * 40)

for name, count in detected_objects.items():
    print(f"{name:<15} : {count}")

print("-" * 40)
print(f"Total Objects : {object_count}")
print("=" * 40)
# ==========================================
# Save Output Image
# ==========================================

output_path = os.path.join(
    OUTPUT_FOLDER,
    OUTPUT_IMAGE
)

cv2.imwrite(
    output_path,
    annotated_image
)

print("✅ Image Saved Successfully")

print(f"📁 Saved At : {output_path}")
# ==========================================
# Display Result
# ==========================================

cv2.imshow(
    WINDOW_NAME,
    annotated_image
)

print("Press Any Key To Close...")

cv2.waitKey(0)
# ==========================================
# Cleanup
# ==========================================

cv2.destroyAllWindows()

print("=" * 60)
print("AI CCTV Analytics Closed Successfully")
print("=" * 60)




