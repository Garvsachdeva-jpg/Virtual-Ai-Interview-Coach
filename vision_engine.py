import os
import cv2
import numpy as np

# Suppress initialization logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class VisionAnalyzer:
    def __init__(self):
        # Load OpenCV's built-in robust Haar Cascade face detector (zero complex dependencies)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def analyze_frame(self, frame):
        """
        Analyzes a single webcam frame for face tracking, gaze-centering,
        and posture composure locally.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

        if len(faces) == 0:
            return {"status": "No face detected", "gaze_ratio": 0, "pitch": 0, "yaw": 0, "roll": 0}

        # Take the primary detected face
        (x, y, w, h) = faces[0]
        
        image_h, image_w, _ = frame.shape
        
        # Calculate face center coordinates relative to frame center
        face_center_x = x + (w / 2)
        face_center_y = y + (h / 2)
        
        frame_center_x = image_w / 2
        frame_center_y = image_h / 2

        # Compute normalized offset for yaw (left/right) and pitch (up/down)
        yaw = round(((face_center_x - frame_center_x) / frame_center_x) * 50, 1)
        pitch = round(((face_center_y - frame_center_y) / frame_center_y) * 50, 1)
        roll = 0.0

        # Gaze Centering Heuristic
        is_centered = abs(yaw) < 15 and abs(pitch) < 15
        gaze_score = 95 if is_centered else 65

        return {
            "status": "Tracking Active",
            "gaze_ratio": gaze_score,
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "face_box": (x, y, w, h)
        }

if __name__ == "__main__":
    # Quick standalone test for your webcam
    cap = cv2.VideoCapture(0)
    analyzer = VisionAnalyzer()
    
    print("Starting webcam test. Press 'q' to exit.")
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            print("Error: Could not read frame from webcam.")
            break
            
        metrics = analyzer.analyze_frame(frame)
        
        # Draw face boundary box if detected
        if "face_box" in metrics:
            x, y, w, h = metrics["face_box"]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(frame, f"Gaze Score: {metrics['gaze_ratio']}%", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Yaw: {metrics['yaw']} | Pitch: {metrics['pitch']}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow("AI Interview Coach - Local Vision Telemetry", frame)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()