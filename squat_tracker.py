import time
import cv2
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "pose_landmarker_lite.task"

# MediaPipe Pose landmark indices for left side
LEFT_SHOULDER = 11
LEFT_HIP = 23
LEFT_KNEE = 25
LEFT_ANKLE = 27

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23),
    (12, 24), (23, 24), (23, 25),
    (24, 26), (25, 27), (26, 28)
]


def calculate_angle(a, b, c):
    """Calculates the angle (in degrees) at joint b given points a, b, c."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle


def is_valid_torso(shoulder, hip):
    """Checks that torso isn't folded sharply forward like a hinge/bow."""
    return abs(shoulder[0] - hip[0]) < 0.24


def draw_pose(image, landmarks):
    h, w, _ = image.shape
    points = []
    for lm in landmarks:
        points.append((int(lm.x * w), int(lm.y * h)))

    for start_idx, end_idx in POSE_PAIRS:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(image, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for px, py in points:
        cv2.circle(image, (px, py), 4, (0, 165, 255), -1)


cap = cv2.VideoCapture(0)
counter = 0
stage = None
standing_hip_y = None
start_time = time.monotonic()

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_poses=1,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

with PoseLandmarker.create_from_options(options) as landmarker:
    failed_reads = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            failed_reads += 1
            if failed_reads > 30:
                print("Camera stopped returning frames.")
                break
            time.sleep(0.05)
            continue

        failed_reads = 0
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((time.monotonic() - start_time) * 1000)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)
        torso_ok = False
        hip_dropped = False

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            draw_pose(frame, landmarks)

            shoulder = [landmarks[LEFT_SHOULDER].x, landmarks[LEFT_SHOULDER].y]
            hip = [landmarks[LEFT_HIP].x, landmarks[LEFT_HIP].y]
            knee = [landmarks[LEFT_KNEE].x, landmarks[LEFT_KNEE].y]
            ankle = [landmarks[LEFT_ANKLE].x, landmarks[LEFT_ANKLE].y]

            torso_ok = is_valid_torso(shoulder, hip)
            angle = calculate_angle(hip, knee, ankle)

            if torso_ok and angle > 160:
                stage = "UP"
                standing_hip_y = hip[1]

            if standing_hip_y is not None:
                # In image coordinates, larger y means lower on screen
                hip_dropped = (hip[1] - standing_hip_y) > 0.06

            knee_px = tuple(np.multiply(knee, [w, h]).astype(int))
            cv2.putText(
                frame,
                f"{int(angle)} deg",
                knee_px,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if torso_ok and hip_dropped and angle < 95 and stage == "UP":
                stage = "DOWN"
                counter += 1

        cv2.rectangle(frame, (0, 0), (350, 80), (245, 117, 16), -1)
        cv2.putText(frame, "REPS", (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, str(counter), (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, "STAGE", (105, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, str(stage) if stage else "-", (100, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, "FORM", (215, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        form_ok = torso_ok and (hip_dropped or stage == "UP")
        cv2.putText(
            frame,
            "OK" if form_ok else "CHECK",
            (215, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0) if form_ok else (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("AI Workout Tracker - Squats", frame)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()