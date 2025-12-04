import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque
import threading
import os

# Initialize Mediapipe FaceMesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)

# ---------- Utility Functions ----------

def euclidean_distance(p1, p2):
    """Calculate Euclidean distance between two normalized landmarks"""
    return np.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

def calculate_EAR(landmarks, eye_indices):
    """Eye Aspect Ratio (EAR) for blink detection"""
    points = [landmarks[idx] for idx in eye_indices]
    A = euclidean_distance(points[1], points[5])
    B = euclidean_distance(points[2], points[4])
    C = euclidean_distance(points[0], points[3])
    return (A + B) / (2.0 * C)

def calculate_mouth_distance(landmarks, mouth_indices):
    """Vertical mouth opening distance (for yawns)"""
    upper_lip = landmarks[mouth_indices[0]]
    lower_lip = landmarks[mouth_indices[1]]
    return euclidean_distance(upper_lip, lower_lip)

def is_looking_away(landmarks):
    """Check if eyes are significantly deviated from nose tip"""
    nose_tip = landmarks[1]
    left_iris = landmarks[473]
    right_iris = landmarks[468]
    left_offset = left_iris.x - nose_tip.x
    right_offset = right_iris.x - nose_tip.x
    return abs(left_offset) > 0.15 or abs(right_offset) > 0.15

def calculate_pupil_size(landmarks, iris_indices):
    """Approximate iris diameter"""
    p1 = landmarks[iris_indices[0]]
    p2 = landmarks[iris_indices[2]]
    return euclidean_distance(p1, p2)

def create_red_overlay(frame):
    """Overlay red tint on alert"""
    overlay = frame.copy()
    overlay[:] = (0, 0, 255)
    return cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

def play_buzzer():
    """Cross-platform buzzer in background thread"""
    def beep():
        if os.name == "nt":  # Windows
            import winsound
            winsound.Beep(1000, 500)
        else:  # Linux/Mac (requires 'sox' installed)
            os.system("play -nq -t alsa synth 0.5 sine 1000 >/dev/null 2>&1")

    threading.Thread(target=beep, daemon=True).start()

# ---------- Parameters ----------

blink_threshold = 0.2
yawn_threshold = 0.05
consecutive_frames = 3
ALERT_DURATION = 6.0
LOOKING_AWAY_THRESHOLD = 10.0
ALERT_PERSIST_DURATION = 10.0
YAWN_WINDOW = 180.0
PUPIL_SIZE_THRESHOLD = 0.05

# State tracking
blink_counter = 0
yawn_counter = 0
blink_frame_count = 0
yawn_frame_count = 0
ear_below_threshold_start = None
looking_away_start = None
alert_start_time = None
alert_active = False
last_buzzer_time = 0
blink_alert_triggered = False
yawn_alert_active = False
alcohol_alert = False

# Buffers
yawn_timestamps = deque()
pupil_sizes = deque(maxlen=30)

# Facial landmark indices
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14]
LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_IRIS = [468, 469, 470, 471, 472]

# ---------- Main Loop ----------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    current_time = time.time()

    # Handle alert persistence
    if alert_active and alert_start_time and (current_time - alert_start_time < ALERT_PERSIST_DURATION):
        frame = create_red_overlay(frame)
        h, w, _ = frame.shape
        alert_text = "ALERT! DROWSINESS OR ALCOHOL DETECTED!"
        text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 2, 3)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (h + text_size[1]) // 2
        cv2.putText(frame, alert_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)

        if current_time - last_buzzer_time > 2.0:
            play_buzzer()
            last_buzzer_time = current_time

    elif alert_active and alert_start_time and (current_time - alert_start_time >= ALERT_PERSIST_DURATION):
        alert_active = False
        alert_start_time = None

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape

            # --- Blink detection ---
            left_ear = calculate_EAR(face_landmarks.landmark, LEFT_EYE)
            right_ear = calculate_EAR(face_landmarks.landmark, RIGHT_EYE)
            ear = (left_ear + right_ear) / 2.0

            if ear < blink_threshold:
                blink_frame_count += 1
                if ear_below_threshold_start is None:
                    ear_below_threshold_start = current_time
                if (current_time - ear_below_threshold_start) >= ALERT_DURATION and not blink_alert_triggered:
                    blink_alert_triggered = True
                    alert_active = True
                    alert_start_time = current_time
            else:
                if blink_frame_count >= consecutive_frames:
                    blink_counter += 1
                blink_frame_count = 0
                ear_below_threshold_start = None
                blink_alert_triggered = False

            # --- Yawn detection ---
            mouth_distance = calculate_mouth_distance(face_landmarks.landmark, MOUTH)
            if mouth_distance > yawn_threshold:
                yawn_frame_count += 1
            else:
                if yawn_frame_count >= consecutive_frames:
                    yawn_counter += 1
                    yawn_timestamps.append(current_time)
                yawn_frame_count = 0

            while yawn_timestamps and current_time - yawn_timestamps[0] > YAWN_WINDOW:
                yawn_timestamps.popleft()

            if len(yawn_timestamps) > 3 and not yawn_alert_active:
                yawn_alert_active = True
                alert_active = True
                alert_start_time = current_time
            elif len(yawn_timestamps) <= 3:
                yawn_alert_active = False

            # --- Looking away ---
            if is_looking_away(face_landmarks.landmark):
                if looking_away_start is None:
                    looking_away_start = current_time
                if (current_time - looking_away_start) >= LOOKING_AWAY_THRESHOLD:
                    alert_active = True
                    alert_start_time = current_time
            else:
                looking_away_start = None

            # --- Pupil size ---
            left_pupil_size = calculate_pupil_size(face_landmarks.landmark, LEFT_IRIS)
            right_pupil_size = calculate_pupil_size(face_landmarks.landmark, RIGHT_IRIS)
            avg_pupil_size = (left_pupil_size + right_pupil_size) / 2.0
            pupil_sizes.append(avg_pupil_size)
            smoothed_pupil_size = np.mean(pupil_sizes)

            if smoothed_pupil_size > PUPIL_SIZE_THRESHOLD:
                alcohol_alert = True
                alert_active = True
                alert_start_time = current_time
            else:
                alcohol_alert = False

            # --- Display Stats ---
            cv2.putText(frame, f"Blinks: {blink_counter}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Yawns: {yawn_counter}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Yawns in 3min: {len(yawn_timestamps)}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(frame, f"Looking Away: {current_time - looking_away_start:.2f}s" if looking_away_start else "Looking Away: 0.00s", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Pupil Size: {smoothed_pupil_size:.3f}", (10, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Alcohol Alert: {'Yes' if alcohol_alert else 'No'}", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow('Driver Drowsiness System', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
