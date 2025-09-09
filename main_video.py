import cv2
import mediapipe as mp
import os

# Initialize Mediapipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

# Create output folder if not exists
output_dir = './output'
os.makedirs(output_dir, exist_ok=True)

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(frame_rgb)

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x1, y1, w, h = bbox.xmin, bbox.ymin, bbox.width, bbox.height

                # Convert to pixel coords
                x1 = int(x1 * W)
                y1 = int(y1 * H)
                w = int(w * W)
                h = int(h * H)

                # Ensure coords are within frame bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x1 + w), min(H, y1 + h)

                # Blur face
                face_roi = frame[y1:y2, x1:x2]
                if face_roi.size > 0:
                    frame[y1:y2, x1:x2] = cv2.blur(face_roi, (90, 90))

        # Show live blurred video
        cv2.imshow("Face Blur - Webcam", frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release webcam
cap.release()
cv2.destroyAllWindows()

# Save a snapshot of last processed frame
cv2.imwrite(os.path.join(output_dir, "blurred_snapshot.png"), frame)
print(f"[INFO] Snapshot saved to {output_dir}/blurred_snapshot.png")
