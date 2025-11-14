import cv2
from ultralytics import YOLO
import numpy as np

# Load YOLOv8 model (best.pt)
yolo_v8_model = YOLO("best.pt")  # Path to your trained model

# Initialize video capture
video_path = "crop videos/video1.mp4"  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

# Get video FPS and total frames
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
video_duration = frame_count / fps

# Tracking variables
vehicle_ids = set()  # Set to store unique vehicle IDs
total_vehicle_count = 0

# Process video frames
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

    # --- Use YOLOv8 for vehicle detection ---
    results = yolo_v8_model.predict(source=frame, show=False, save=False, conf=0.5)  # Adjust confidence threshold
    annotated_frame = results[0].plot()  # Annotated frame with YOLOv8 detections

    # Loop through each detection and check if it's a vehicle
    for obj in results[0].boxes.data:
        class_id = int(obj[5])  # Get class ID (6th element is the class)
        confidence = obj[4]  # Confidence score
        if confidence > 0.5:  # Filter detections based on confidence threshold
            # Check if it's a vehicle class (You can adjust the class_id range based on your model)
            if class_id in [2, 3, 5, 7]:  # Class IDs for car, truck, bus, and motorbike in COCO dataset
                total_vehicle_count += 1
                vehicle_ids.add(class_id)  # Adding to set to ensure unique count

    # Display total vehicle count on the frame
    cv2.putText(annotated_frame, f"Total Vehicles Detected: {total_vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Resize the frame to a smaller size for display
    resized_frame = cv2.resize(annotated_frame, (640, 360))

    # Show the resized frame
    cv2.imshow("Vehicle Detection with YOLOv8", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Output results
print(f"Total Detected Vehicles in Video: {total_vehicle_count}")