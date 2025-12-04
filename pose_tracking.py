import cv2
import mediapipe as mp
import csv
import time

class PoseLogger:
    def __init__(self, filename='pose_data.csv'):
        self.filename = filename
        self.file = None
        self.writer = None

    def __enter__(self):
        self.file = open(self.filename, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['timestamp', 'nose_x', 'nose_y', 'right_wrist_x', 'right_wrist_y'])
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

    def log(self, results):
        row = [time.time()]
        
        # Nose logic
        if results.pose_landmarks:
            nose = results.pose_landmarks.landmark[mp.solutions.holistic.PoseLandmark.NOSE]
            row.extend([nose.x, nose.y])
        else:
            row.extend([0, 0])

        # Wrist logic
        if results.right_hand_landmarks:
            wrist = results.right_hand_landmarks.landmark[0]
            row.extend([wrist.x, wrist.y])
        else:
            row.extend([0, 0])
            
        self.writer.writerow(row)

class PoseApp:
    def __init__(self):
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils
        self.cap = cv2.VideoCapture(0)

    def run(self):
        print("Initializing Pose Tracking... Press 'q' to exit.")
        
        if not self.cap.isOpened():
            print("Error: Camera unavailable.")
            return

        with self.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            with PoseLogger() as logger:
                while True:
                    ret, frame = self.cap.read()
                    if not ret: break

                    # Convert and Process
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = holistic.process(frame_rgb)

                    # Visuals
                    self.mp_drawing.draw_landmarks(frame, results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS)
                    self.mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)
                    self.mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)

                    # Data Recording
                    try:
                        logger.log(results)
                    except Exception:
                        pass

                    cv2.imshow('Pose Tracking Module', frame)
                    
                    if cv2.waitKey(10) & 0xFF == ord('q'):
                        break
        
        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = PoseApp()
    app.run()