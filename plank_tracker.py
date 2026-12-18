import time
import cv2
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "pose_landmarker_lite.task"

# MediaPipe Pose landmark indices
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23),
    (12, 24), (23, 24), (23, 25),
    (24, 26), (25, 27), (26, 28)
]


def calculate_angle(a, b, c):
    """Angle (in degrees) at point b formed by a-b-c."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return angle


def pick_better_side(landmarks):
    """Picks left or right side based on average visibility score."""
    left_vis = np.mean([
        getattr(landmarks[i], "visibility", 0.5)
        for i in (LEFT_SHOULDER, LEFT_HIP, LEFT_ANKLE)
    ])
    right_vis = np.mean([
        getattr(landmarks[i], "visibility", 0.5)
        for i in (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE)
    ])
    if right_vis > left_vis:
        return RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE
    return LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE


def evaluate_plank(shoulder, hip, ankle):
    """
    Returns (status_label, is_valid_plank, hip_angle).
    status_label: 'HOLD', 'SAG', 'PIKE', 'NOT HORIZONTAL'
    """
    dx = abs(ankle[0] - shoulder[0])
    dy = abs(ankle[1] - shoulder[1])

    # Must be mostly horizontal (side profile) rather than standing/sitting
    if dx < dy * 1.15:
        return "NOT HORIZONTAL", False, 0.0

    hip_angle = calculate_angle(shoulder, hip, ankle)

    # Straight body line is ~180 deg; allow tolerance for camera perspective
    if hip_angle < 152:
        # Determine whether hips dropped below or lifted above the shoulder-ankle line
        line_t = (hip[0] - shoulder[0]) / (ankle[0] - shoulder[0] + 1e-6)
        line_t = np.clip(line_t, 0.0, 1.0)
        expected_hip_y = shoulder[1] + line_t * (ankle[1] - shoulder[1])
        if hip[1] > expected_hip_y + 0.03:
            return "SAG", False, hip_angle
        return "PIKE", False, hip_angle

    return "HOLD", True, hip_angle


def draw_pose(image, landmarks):
    h, w, _ = image.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start_idx, end_idx in POSE_PAIRS:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(image, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for px, py in points:
        cv2.circle(image, (px, py), 4, (0, 165, 255), -1)


def format_time(seconds):
    mins = int(seconds // 60)
    secs = seconds % 60
    return f"{mins:02d}:{secs:04.1f}"


cap = cv2.VideoCapture(0)
hold_seconds = 0.0
last_frame_time = time.monotonic()
start_time = last_frame_time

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
        now = time.monotonic()
        dt = now - last_frame_time
        last_frame_time = now

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((now - start_time) * 1000)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        status = "NO POSE"
        valid_plank = False
        hip_angle = 0.0

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]
            draw_pose(frame, landmarks)

            s_idx, h_idx, _, a_idx = pick_better_side(landmarks)
            shoulder = [landmarks[s_idx].x, landmarks[s_idx].y]
            hip = [landmarks[h_idx].x, landmarks[h_idx].y]
            ankle = [landmarks[a_idx].x, landmarks[a_idx].y]

            status, valid_plank, hip_angle = evaluate_plank(shoulder, hip, ankle)

            if valid_plank:
                hold_seconds += dt

            hip_px = tuple(np.multiply(hip, [w, h]).astype(int))
            cv2.putText(
                frame,
                f"Hip: {int(hip_angle)} deg",
                hip_px,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if valid_plank else (0, 165, 255),
                2,
                cv2.LINE_AA,
            )

        # HUD banner
        cv2.rectangle(frame, (0, 0), (430, 85), (245, 117, 16), -1)
        cv2.putText(frame, "HOLD TIME", (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, format_time(hold_seconds), (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, "STATUS", (235, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        status_color = (0, 255, 0) if valid_plank else (0, 0, 255)
        cv2.putText(frame, status, (235, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2, cv2.LINE_AA)

        cv2.imshow("AI Workout Tracker - Plank", frame)

        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            hold_seconds = 0.0

cap.release()
cv2.destroyAllWindows()