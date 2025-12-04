from flask import Flask, render_template, request, jsonify, Response, send_file
import cv2
import mediapipe as mp
import csv
import time
import math
import os
import traceback
from dataclasses import dataclass

app = Flask(__name__)

# --- Configuration & Constants (Encapsulated) ---
@dataclass
class CameraConfig:
    fx: float = 954.0875
    fy: float = 949.9160
    cx: float = 660.5721
    cy: float = 329.7881
    width: int = 1280
    height: int = 720
    baseline: float = 8.0

##z=25

class StereoCamera:
    """Handles all geometric calculations for stereo vision."""
    def __init__(self, config: CameraConfig):
        self.cfg = config

    def _get_intrinsics(self, current_w, current_h):
        """Calculates dynamic intrinsics based on current image resolution."""
        sx = current_w / self.cfg.width
        sy = current_h / self.cfg.height
        return (
            self.cfg.fx * sx,
            self.cfg.fy * sy,
            self.cfg.cx * sx,
            self.cfg.cy * sy
        )

    def calculate_depth(self, x_left, x_right, img_w, img_h):
        """Computes depth Z based on disparity."""
        fx, _, _, _ = self._get_intrinsics(img_w, img_h)
        disparity = abs(x_left - x_right)
        
        if disparity < 1e-5:
            raise ValueError("Zero disparity detected (clicked same point).")
            
        z = (fx * self.cfg.baseline) / disparity
        return z, disparity

    def calculate_3d_distance(self, p1, p2, z_depth, img_w, img_h):
        """Back-projects 2D points to 3D and computes Euclidean distance."""
        fx, fy, cx, cy = self._get_intrinsics(img_w, img_h)

        def unproject(p):
            x_3d = (p['x'] - cx) * z_depth / fx
            y_3d = (p['y'] - cy) * z_depth / fy
            return x_3d, y_3d

        x1, y1 = unproject(p1)
        x2, y2 = unproject(p2)

        return math.hypot(x2 - x1, y2 - y1)

class PoseStreamer:
    """Manages the webcam stream and CSV logging context."""
    def __init__(self, output_path):
        self.output_path = output_path
        self.mp_holistic = mp.solutions.holistic
        self.mp_drawing = mp.solutions.drawing_utils

    def _init_csv(self):
        try:
            with open(self.output_path, 'w', newline='') as f:
                csv.writer(f).writerow(['timestamp', 'nose_x', 'nose_y', 'right_wrist_x', 'right_wrist_y'])
        except IOError:
            print("Warning: Unable to initialize CSV file.")

    def _process_landmarks(self, results):
        """Extracts coordinates into a flattened list."""
        data = [time.time()]
        
        # Helper to extract point safely
        def get_point(landmarks, idx):
            if landmarks:
                lm = landmarks.landmark[idx]
                return [lm.x, lm.y]
            return [0.0, 0.0]

        data.extend(get_point(results.pose_landmarks, self.mp_holistic.PoseLandmark.NOSE))
        
        # Wrist is index 0 in hand landmarks
        if results.right_hand_landmarks:
            lm = results.right_hand_landmarks.landmark[0]
            data.extend([lm.x, lm.y])
        else:
            data.extend([0.0, 0.0])
            
        return data

    def stream(self):
        self._init_csv()
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Camera Error: Device not found.")
            return

        try:
            with self.mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
                while True:
                    success, frame = cap.read()
                    if not success: break

                    # Processing
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = holistic.process(rgb_frame)

                    # Drawing
                    for lms, conn in [
                        (results.pose_landmarks, self.mp_holistic.POSE_CONNECTIONS),
                        (results.left_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS),
                        (results.right_hand_landmarks, self.mp_holistic.HAND_CONNECTIONS)
                    ]:
                        self.mp_drawing.draw_landmarks(frame, lms, conn)

                    # Logging
                    try:
                        row_data = self._process_landmarks(results)
                        with open(self.output_path, 'a', newline='') as f:
                            csv.writer(f).writerow(row_data)
                    except Exception:
                        pass # Ignore write errors to keep stream alive

                    # Encoding
                    flag, encoded_image = cv2.imencode('.jpg', frame)
                    if not flag: continue
                    
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpg\r\n\r\n' + encoded_image.tobytes() + b'\r\n')
        finally:
            cap.release()

# --- Global Instances ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'pose_data.csv')
camera_system = StereoCamera(CameraConfig())

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/calculate_stereo', methods=['POST'])
def handle_stereo_calc():
    try:
        req = request.get_json()
        z, disp = camera_system.calculate_depth(
            req['p_left']['x'], 
            req['p_right']['x'], 
            req['img_w'], 
            req['img_h']
        )
        print(f"Stereo Computed: Disparity {disp:.2f}px -> Depth {z:.2f}cm")
        return jsonify({"Z": round(z, 4), "disparity": round(disp, 2)})
    except ValueError as e:
        return jsonify({"error": str(e)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": "Internal Calculation Error"}), 500

@app.route('/calculate_dist', methods=['POST'])
def handle_dist_calc():
    try:
        req = request.get_json()
        distance = camera_system.calculate_3d_distance(
            req['p1'], 
            req['p2'], 
            float(req['Z']), 
            req['img_w'], 
            req['img_h']
        )
        return jsonify({"dist_cm": round(distance, 2)})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/video_feed')
def video_feed():
    streamer = PoseStreamer(CSV_PATH)
    return Response(streamer.stream(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/download_csv')
def serve_csv():
    if os.path.exists(CSV_PATH):
        return send_file(CSV_PATH, as_attachment=True)
    return "Data file missing. Run pose tracking first.", 404

if __name__ == '__main__':
    app.run(debug=True, threaded=True)