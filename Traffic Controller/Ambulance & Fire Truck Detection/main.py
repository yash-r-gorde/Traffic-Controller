import cv2
from ultralytics import YOLO

# Load the YOLOv8 model (make sure you have the YOLOv8 weights file, e.g., best.pt)
model = YOLO("detect/train/weights/best.pt")  # Use yolov8s.pt or other versions as needed

# Open the camera (change the index if the default camera is not the one you want to use)
cap = cv2.VideoCapture(0)  # 0 is usually the default camera

if not cap.isOpened():
    print("Error: Could not open the camera.")
    exit()

print("Press 'q' to quit the application.")

# Get the class names from the model (all class names it can detect)
class_names = model.names  # This will return a dictionary where index -> class name

# Initialize counters for each class category
total_vehicle_count = 0
ambulance_count = 0
firebrigade_count = 0

while True:
    # Capture a frame from the camera
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame from the camera.")
        break

    # Run YOLOv8 inference on the frame with a 60% confidence threshold
    results = model.predict(source=frame, show=False, save=False, conf=0.6)  # Confidence threshold set to 60%

    # Annotate the frame with the results
    for result in results[0].boxes.data:  # Iterate over each detected box
        class_id = int(result[5])  # Get the class ID
        confidence = result[4]  # Get the confidence of detection

        # Only count detections with confidence greater than or equal to 60%
        if confidence >= 0.6:
            # Get the class name based on class ID
            class_name = class_names[class_id]

            # Update the appropriate counter based on the detected class
            if class_name.lower() in ["car"]:  # Car is for total vehicle count
                total_vehicle_count += 1
            elif class_name.lower() == "ambulance":  # Ambulance class
                ambulance_count += 1
            elif class_name.lower() == "fire truck":  # Fire truck class
                firebrigade_count += 1

    # Render the results on the frame
    annotated_frame = results[0].plot()

    # Display the counts dynamically for each category
    cv2.putText(annotated_frame, f"Total Vehicles: {total_vehicle_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_frame, f"Ambulances: {ambulance_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(annotated_frame, f"Fire Brigades: {firebrigade_count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # Display the annotated frame
    cv2.imshow("YOLOv8 Camera Feed", annotated_frame)

    # Quit the application when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()

# Print the final counts after closing the window
print(f"Total Vehicles: {total_vehicle_count}")
print(f"Ambulances: {ambulance_count}")
print(f"Fire Brigades: {firebrigade_count}")
