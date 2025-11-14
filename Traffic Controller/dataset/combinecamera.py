import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque

# Load the YOLOv8 model (best.pt)
yolo_v8_model = YOLO("best.pt")

# Load YOLOv3 model for vehicle detection
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load class labels (e.g., from coco.names for YOLOv3)
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

# Define vehicle classes for YOLOv3
vehicle_classes = ["car", "truck", "bus", "motorbike", "bicycle"]
# Add ambulance and fire brigade classes for YOLOv8
emergency_vehicle_classes = ["ambulance", "fire brigade"]

# Initialize camera capture
cap = cv2.VideoCapture(0)  # 0 for the default camera; replace with camera index if necessary

# Tracking variables for YOLOv3 vehicle tracking
vehicle_trackers = {}
vehicle_ids = 0
total_vehicle_count = 0
ambulance_count = 0
firebrigade_count = 0

# Function to calculate the centroid of a bounding box
def calculate_centroid(x, y, w, h):
    return int(x + w / 2), int(y + h / 2)

# Function to assign a unique ID to each new vehicle detected (YOLOv3)
def assign_vehicle_id(centroid, vehicle_trackers, max_distance=50):
    global vehicle_ids, total_vehicle_count
    for vehicle_id, tracked_centroid in vehicle_trackers.items():
        distance = np.linalg.norm(np.array(centroid) - np.array(tracked_centroid))
        if distance < max_distance:
            vehicle_trackers[vehicle_id] = centroid
            return vehicle_id
    vehicle_ids += 1
    total_vehicle_count += 1                                                              
    vehicle_trackers[vehicle_ids] = centroid
    return vehicle_ids

print("Press 'q' to quit the application.")

# Process video frames from the camera
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # --- Use YOLOv8 for detection ---
    # Run YOLOv8 inference on the frame
    results = yolo_v8_model.predict(source=frame, show=False, save=False, conf=0.5)  # Adjust confidence threshold as needed
    annotated_frame = results[0].plot()  # Annotated frame with YOLOv8 detections

    # --- Use YOLOv3 for vehicle detection and counting ---
    height, width, channels = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    boxes, confidences, class_ids, centroids = [], [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5 and classes[class_id] in vehicle_classes + emergency_vehicle_classes:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
                centroids.append(calculate_centroid(x, y, w, h))

    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            centroid = centroids[i]

            # Assign an ID to each detected vehicle (YOLOv3)
            vehicle_id = assign_vehicle_id(centroid, vehicle_trackers)

            # Count ambulance and fire brigade separately
            if label == "ambulance":
                ambulance_count += 1
                color = (0, 0, 255)  # Red for ambulance
            elif label == "fire brigade":
                firebrigade_count += 1
                color = (0, 0, 255)  # Red for fire brigade
            else:
                color = (0, 255, 0)  # Green for other vehicles

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {vehicle_id}: {round(confidence, 2)}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Display total vehicle count on the frame
    cv2.putText(frame, f"Total Vehicles: {total_vehicle_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(frame, f"Ambulances: {ambulance_count}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(frame, f"Fire Brigades: {firebrigade_count}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Resize the frame for display
    resized_frame = cv2.resize(frame, (640, 360))

    # Show the frame
    cv2.imshow("Combined YOLOv8 and YOLOv3 Detection", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Print final total vehicle count
print(f"Total Detected Vehicles from Camera: {total_vehicle_count}")
print(f"Total Ambulances: {ambulance_count}")
print(f"Total Fire Brigades: {firebrigade_count}")
