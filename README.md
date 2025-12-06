SmartSwing Analyzer
===================
A Computer Vision Golf Swing Analysis System

FILES INCLUDED:
1. smart_swing.py            - The main AI application code.
2. swing_history.csv         - Data log of swing sessions.
3. progress_chart.png        - Graph showing golfer improvement over time.
4. swing_analysis_final.mp4  - Video proof of the overlay system working.
5. chart.py                  - Script to generate the progress graph.

HOW TO RUN:
1. Install dependencies:
   pip install opencv-python mediapipe numpy pandas matplotlib

2. Run the Analyzer:
   python smart_swing.py
   (Press 'q' to quit the video window)

3. View Progress:
   python chart.py
   (This generates the 'progress_chart.png' image)

FEATURES IMPLEMENTED:
- Automatic Swing Detection (Address -> Backswing -> Finish)
- Biomechanical Analysis (Shoulder Turn & Hip Rotation in Degrees)
- Real-time Visual Feedback (Skeleton overlay & corrective text)
- Performance Scoring (0-100 Scale)
- Session Logging & Progress Tracking (CSV + Graph)

NOTES:
- The system uses MediaPipe Pose Estimation for keypoint tracking.
- Ensure 'golf_sample.mp4' is in the folder before running.