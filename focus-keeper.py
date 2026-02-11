import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import threading
import time
import random
from collections import deque

# ===================== CONFIG =====================
HEAD_YAW_THRESHOLD = 20      # degrees
EYE_CENTER_THRESH = 0.08     # gaze tolerance
DEAD_ZONE = 4                # degrees
SMOOTHING_FRAMES = 7
DISTRACT_TIME = 1.2          # seconds
COOLDOWN_SECONDS = 5
# =================================================

FACTS = [
    "Eyes on the screen.",
    "Lock in.",
    "Stay focused.",
    "Back to work."
]

# ---------------- MediaPipe ----------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------------- TTS ----------------
is_speaking = False
last_speech_time = 0

def speak_warning():
    global is_speaking, last_speech_time
    now = time.time()
    if is_speaking or now - last_speech_time < COOLDOWN_SECONDS:
        return

    is_speaking = True
    last_speech_time = now

    def run():
        global is_speaking
        try:
            tts = pyttsx3.init()
            tts.say(random.choice(FACTS))
            tts.runAndWait()
        except:
            pass
        is_speaking = False

    threading.Thread(target=run, daemon=True).start()

# ---------------- Head Pose ----------------
def get_head_pose(frame, lm):
    h, w, _ = frame.shape

    image_points = np.array([
        (lm.landmark[1].x * w, lm.landmark[1].y * h),    # Nose
        (lm.landmark[199].x * w, lm.landmark[199].y * h),# Chin
        (lm.landmark[33].x * w, lm.landmark[33].y * h),  # Left eye
        (lm.landmark[263].x * w, lm.landmark[263].y * h),# Right eye
        (lm.landmark[61].x * w, lm.landmark[61].y * h),  # Left mouth
        (lm.landmark[291].x * w, lm.landmark[291].y * h) # Right mouth
    ], dtype="double")

    model_points = np.array([
        (0, 0, 0),
        (0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ])

    cam_matrix = np.array([
        [w, 0, w / 2],
        [0, w, h / 2],
        [0, 0, 1]
    ], dtype="double")

    _, rvec, _ = cv2.solvePnP(model_points, image_points, cam_matrix, np.zeros((4, 1)))
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)

    pitch = angles[0]
    yaw = -angles[1]
    return pitch, yaw

# ---------------- Eye Gaze ----------------
def get_eye_gaze(lm, w):
    left_corner = lm.landmark[33].x * w
    right_corner = lm.landmark[133].x * w
    iris_x = lm.landmark[468].x * w

    gaze_ratio = (iris_x - left_corner) / (right_corner - left_corner)
    return gaze_ratio  # ~0.5 = center

# ---------------- Camera ----------------
cap = cv2.VideoCapture(0)

neutral_pitch = None
neutral_yaw = None

pitch_hist = deque(maxlen=SMOOTHING_FRAMES)
yaw_hist = deque(maxlen=SMOOTHING_FRAMES)

distract_start = None

print("▶ Look normally at the screen and press 'C' to calibrate")

# ===================== MAIN LOOP =====================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    distracted = False

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0]

        pitch, yaw = get_head_pose(frame, lm)
        gaze = get_eye_gaze(lm, w)

        if neutral_pitch is not None:
            pitch -= neutral_pitch
            yaw -= neutral_yaw

            pitch_hist.append(pitch)
            yaw_hist.append(yaw)

            pitch_s = np.mean(pitch_hist)
            yaw_s = np.mean(yaw_hist)

            if abs(pitch_s) < DEAD_ZONE:
                pitch_s = 0
            if abs(yaw_s) < DEAD_ZONE:
                yaw_s = 0

            eyes_centered = abs(gaze - 0.5) < EYE_CENTER_THRESH

            # -------- DEBUG OVERLAY --------
            cv2.putText(frame, f"Yaw: {yaw_s:.1f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(frame, f"Gaze: {gaze:.2f}", (20, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

            iris_px = int(lm.landmark[468].x * w)
            iris_py = int(lm.landmark[468].y * h)
            cv2.circle(frame, (iris_px, iris_py), 4,
                       (0,255,0) if eyes_centered else (0,0,255), -1)

            # -------- FINAL FUSION LOGIC --------
            if abs(yaw_s) > HEAD_YAW_THRESHOLD or not eyes_centered:
                if distract_start is None:
                    distract_start = time.time()
                elif time.time() - distract_start > DISTRACT_TIME:
                    distracted = True
            else:
                distract_start = None

        else:
            cv2.putText(frame, "Press C to calibrate",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0,0,255), 2)

    if distracted:
        speak_warning()
        cv2.putText(frame, "LOOK AT SCREEN",
                    (150, 240),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0,0,255), 4)

    cv2.imshow("Focus Keeper", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('c') and results.multi_face_landmarks:
        neutral_pitch, neutral_yaw = pitch, yaw
        pitch_hist.clear()
        yaw_hist.clear()
        distract_start = None
        print("✅ Calibrated")
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()