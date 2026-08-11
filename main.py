import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("yolo11n.pt")

# Open the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

print("AI Object Detection started.")
print("Press 'q' to exit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read camera frame.")
        break

    # Run object detection
    results = model(frame, verbose=False)

    # Draw detection results
    annotated_frame = results[0].plot()

    # Display the result
    cv2.imshow("AI Object Detection & Surveillance", annotated_frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")
