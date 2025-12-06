import cv2
import mediapipe as mp
import numpy as np
import math
import sys
import csv
import os
from datetime import datetime

# --- CONFIGURATION ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
# Increased model complexity for better 3D depth accuracy
pose = mp_pose.Pose(static_image_mode=False, 
                    model_complexity=2, 
                    min_detection_confidence=0.5, 
                    min_tracking_confidence=0.5)

class SmartSwingAnalyzer:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.cap = cv2.VideoCapture(input_path)
        self.writer = None 
        
        # --- METRICS STATE ---
        self.swing_state = "ADDRESS" 
        self.lowest_wrist_y = 1.0 
        
        # Metrics Tracking
        self.max_shoulder_turn = 0  # Rotation around spine (Z-axis)
        self.max_shoulder_tilt = 0  # Side bend (XY-plane)
        self.max_hip_turn = 0
        self.scores = []
        
        if not self.cap.isOpened():
            print(f"Error: Could not open video file: {input_path}")
            sys.exit()

    def calculate_3d_angle(self, p1, p2):
        """ 
        Calculates the rotation (Turn) in the Top-Down view (XZ plane).
        Uses MediaPipe's Z-coordinate to estimate depth.
        """
        # p = [x, y, z]
        # Calculate angle relative to the camera axis
        dz = p1[2] - p2[2]
        dx = p1[0] - p2[0]
        
        # Calculate angle in radians
        theta = math.atan2(dz, dx)
        angle = abs(math.degrees(theta))
        
        # Normalize: 0 degrees = Facing Camera directly
        # If angle is near 180 (facing camera but calculated backwards), fix it
        if angle > 90:
            angle = 180 - angle
            
        return int(angle)

    def calculate_2d_tilt(self, p1, p2):
        """ Calculates the Side Bend (Tilt) in the Front view (XY plane). """
        dy = p1[1] - p2[1]
        dx = p1[0] - p2[0]
        # Simple slope angle
        angle = abs(math.degrees(math.atan2(dy, dx)))
        # Normalize: Horizontal = 0 degrees
        if angle > 90:
            angle = abs(180 - angle)
        return int(angle)

    def calculate_arm_angle(self, a, b, c):
        """ 3-point angle for arm straightness """
        a = np.array([a[0], a[1]])
        b = np.array([b[0], b[1]])
        c = np.array([c[0], c[1]])
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        if angle > 180.0: angle = 360-angle
        return int(angle)

    def save_session(self, final_score):
        file_exists = os.path.isfile('swing_history.csv')
        with open('swing_history.csv', mode='a', newline='') as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(['Date', 'Video', 'Score', 'Max_Shoulder_Turn', 'Max_Hip_Turn'])
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                self.input_path,
                final_score,
                self.max_shoulder_turn,
                self.max_hip_turn
            ])
        print(f"\n[DATA SAVED] Session logged to swing_history.csv")

    def process_frame(self, frame):
        # Resize
        target_width = 800
        h, w, _ = frame.shape
        scale = target_width / w
        target_height = int(h * scale)
        frame = cv2.resize(frame, (target_width, target_height))
        h, w, _ = frame.shape 
        
        # Config
        font_scale = w / 1000.0 * 1.6 
        box_height = int(h * 0.22)
        
        # AI Processing
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            
            # Helper: Get [x, y, z]
            # x, y are scaled to pixels. z is kept as relative scale roughly matching x
            def get_point(landmark):
                return [landmark.x * w, landmark.y * h, landmark.z * w]

            # --- 1. KEYPOINTS ---
            # Shoulders
            l_sh = get_point(lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value])
            r_sh = get_point(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value])
            # Hips
            l_hip = get_point(lm[mp_pose.PoseLandmark.LEFT_HIP.value])
            r_hip = get_point(lm[mp_pose.PoseLandmark.RIGHT_HIP.value])
            # Arms
            l_wrist = get_point(lm[mp_pose.PoseLandmark.LEFT_WRIST.value])
            l_elbow = get_point(lm[mp_pose.PoseLandmark.LEFT_ELBOW.value])
            
            # --- 2. BIOMECHANICS (Corrected 3D Math) ---
            # TURN (Rotation around spine)
            shoulder_turn = self.calculate_3d_angle(l_sh, r_sh)
            hip_turn = self.calculate_3d_angle(l_hip, r_hip)
            
            # TILT (Side bend)
            shoulder_tilt = self.calculate_2d_tilt(l_sh, r_sh)
            
            # Arm Structure
            arm_angle = self.calculate_arm_angle(l_sh, l_elbow, l_wrist)

            # --- 3. SWING LOGIC ---
            wrist_y = lm[mp_pose.PoseLandmark.LEFT_WRIST.value].y
            
            if self.swing_state == "ADDRESS":
                if wrist_y > self.lowest_wrist_y: self.lowest_wrist_y = wrist_y
                if wrist_y < (self.lowest_wrist_y - 0.05): self.swing_state = "BACKSWING"
            
            elif self.swing_state == "BACKSWING":
                # Track Peak Rotations
                self.max_shoulder_turn = max(self.max_shoulder_turn, shoulder_turn)
                self.max_shoulder_tilt = max(self.max_shoulder_tilt, shoulder_tilt)
                self.max_hip_turn = max(self.max_hip_turn, hip_turn)
                
                if wrist_y > (self.lowest_wrist_y - 0.05): self.swing_state = "DOWNSWING"

            elif self.swing_state == "DOWNSWING":
                if wrist_y > (self.lowest_wrist_y - 0.1): self.swing_state = "FINISH"

            # --- 4. SCORING ---
            current_score = 100
            
            # Penalty: Bent Arm
            if self.swing_state == "BACKSWING" and arm_angle < 140:
                current_score -= 20
                cv2.putText(image, "STRAIGHTEN ARM!", (50, int(h/2)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), 3)

            # Penalty: Poor Shoulder Turn (< 70 degrees is weak)
            if self.swing_state == "BACKSWING" and shoulder_turn < 45:
                 current_score -= 10
            
            self.scores.append(current_score)

            # --- 5. VISUALS ---
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            
            # Draw Spine Axis (approx)
            mid_shoulder = [(l_sh[0]+r_sh[0])/2, (l_sh[1]+r_sh[1])/2]
            mid_hip = [(l_hip[0]+r_hip[0])/2, (l_hip[1]+r_hip[1])/2]
            cv2.line(image, (int(mid_shoulder[0]), int(mid_shoulder[1])), 
                            (int(mid_hip[0]), int(mid_hip[1])), (255, 255, 0), 2)

            # Dashboard
            cv2.rectangle(image, (0,0), (int(w*0.5), box_height), (245, 117, 16), -1)
            line_s = int(box_height / 5)
            
            cv2.putText(image, f'State: {self.swing_state}', (10, line_s), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.6, (255,255,255), 2)
            cv2.putText(image, f'Score: {current_score}', (10, line_s*2), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.6, (255,255,255), 2)
            cv2.putText(image, f'S-Turn: {shoulder_turn} deg', (10, line_s*3), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.6, (255,255,255), 2)
            cv2.putText(image, f'H-Turn: {hip_turn} deg', (10, line_s*4), cv2.FONT_HERSHEY_SIMPLEX, font_scale*0.6, (255,255,255), 2)

        return image

    def run(self):
        print(f"Processing video: {self.input_path}...")
        
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret: break
            
            output_frame = self.process_frame(frame)
            
            if self.writer is None:
                h, w, _ = output_frame.shape
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.writer = cv2.VideoWriter(self.output_path, fourcc, fps, (w, h))

            self.writer.write(output_frame)
            cv2.imshow('SmartSwing Pro 3D', output_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        
        final_score = int(sum(self.scores) / len(self.scores)) if self.scores else 0
        
        print(f"\n--- FINAL SESSION SUMMARY ---")
        print(f"Swing Accuracy Score: {final_score}/100")
        print(f"Max Shoulder Rotation: {self.max_shoulder_turn} deg (Target: >90)")
        print(f"Max Hip Rotation:      {self.max_hip_turn} deg (Target: >45)")
        
        self.save_session(final_score)
        
        self.cap.release()
        if self.writer: self.writer.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":

    input_video = 'golf_sample.mp4'  
    output_video = 'swing_analysis_final.mp4'
    
    analyzer = SmartSwingAnalyzer(input_video, output_video)
    analyzer.run()