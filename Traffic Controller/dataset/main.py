import cv2
from ultralytics import YOLO

# Load the YOLOv8 model (make sure you have the YOLOv8 weights file, e.g., yolov8n.pt)
model = YOLO("detect/train/weights/best.pt")  # Use yolov8s.pt or other versions as needed

# Open the camera (change the index if the default camera is not the one you want to use)
cap = cv2.VideoCapture(0)  # 0 is usually the default camera

if not cap.isOpened():
    print("Error: Could not open the camera.")
    exit()

print("Press 'q' to quit the application.")

while True:
    # Capture a frame from the camera
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame from the camera.")
        break

    # Run YOLOv8 inference on the frame
    results = model.predict(source=frame, show=False, save=False, conf=0.5)  # Adjust confidence threshold as needed

    # Annotate the frame with the results
    annotated_frame = results[0].plot()

    # Display the annotated frame
    cv2.imshow("YOLOv8 Camera Feed", annotated_frame)

    # Quit the application when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
