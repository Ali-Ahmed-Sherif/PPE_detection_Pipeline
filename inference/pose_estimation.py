import os
import cv2
import math
import mediapipe as mp

# Setup internal task options and tracking handles
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker_full.task")
VIDEO_INPUT = os.path.join(SCRIPT_DIR, "videos", "video2.mp4")

def calculate_torso_angle(shoulder, hip):
    """
    Calculates the absolute angle of the torso relative to the ground plane.
    90 degrees is perfectly upright. 0 degrees is perfectly flat/horizontal.
    """
    delta_x = shoulder.x - hip.x
    delta_y = shoulder.y - hip.y
    angle_rad = math.atan2(abs(delta_y), abs(delta_x))
    return math.degrees(angle_rad)

def draw_skeleton_manually(frame, landmarks, w, h):
    """
    Draws critical skeleton links manually to avoid legacy drawing dependencies.
    """
    # Color definition: Blue for links, Green for joints
    link_color = (255, 0, 0)
    joint_color = (0, 255, 0)

    # Key skeletal connectivity mapping indices
    connections = [
        (11, 12), (11, 23), (12, 24), (23, 24), # Torso box
        (11, 13), (13, 15), (12, 14), (14, 16), # Arms
        (23, 25), (25, 27), (24, 26), (26, 28)  # Legs
    ]

    # Convert normalized coordinates to absolute pixels and draw circles
    pixel_points = {}
    for idx, lm in enumerate(landmarks):
        cx, cy = int(lm.x * w), int(lm.y * h)
        pixel_points[idx] = (cx, cy)
        cv2.circle(frame, (cx, cy), 4, joint_color, -1)

    # Draw connection lines safely
    for start, end in connections:
        if start in pixel_points and end in pixel_points:
            cv2.line(frame, pixel_points[start], pixel_points[end], link_color, 2)

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Missing model weights file. Place 'pose_landmarker_full.task' inside: {SCRIPT_DIR}")
        return

    if not os.path.exists(VIDEO_INPUT):
        print(f"Error: Could not find video file at '{VIDEO_INPUT}'")
        return

    # Configure options for video stream tracking
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5
    )

    cap = cv2.VideoCapture(VIDEO_INPUT)
    window_name = "Industrial Pose Danger Monitoring System"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 600)

    print("MediaPipe Tasks framework initialized successfully.")
    print("Processing video frames. Press 'Q' inside the window canvas to exit.\n")

    previous_nose_y = None
    frame_idx = 0

    with PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            h_img, w_img, _ = frame.shape

            # Calculate accurate running timestamps in milliseconds for the task runner
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

            # Convert colorspace from BGR to RGB for execution processing
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            # Run inference pass
            detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)

            status_text = "Status: Safe"
            status_color = (0, 255, 0) 

            if detection_result.pose_landmarks:
                # Extract first detected skeleton pose from list collection
                landmarks = detection_result.pose_landmarks[0]
                
                # Draw links manually onto our frame canvas
                draw_skeleton_manually(frame, landmarks, w_img, h_img)

                # Map specific target landmarker elements (0: Nose, 11: L_Shoulder, 12: R_Shoulder, 23: L_Hip, 24: R_Hip)
                nose = landmarks[0]
                left_shoulder = landmarks[11]
                right_shoulder = landmarks[12]
                left_hip = landmarks[23]
                right_hip = landmarks[24]

                # Center calculations for torso monitoring points
                mid_shoulder_x = (left_shoulder.x + right_shoulder.x) / 2.0
                mid_shoulder_y = (left_shoulder.y + right_shoulder.y) / 2.0
                mid_hip_x = (left_hip.x + right_hip.x) / 2.0
                mid_hip_y = (left_hip.y + right_hip.y) / 2.0

                class Point:
                    def __init__(self, x, y):
                        self.x = x
                        self.y = y

                current_shoulder = Point(mid_shoulder_x, mid_shoulder_y)
                current_hip = Point(mid_hip_x, mid_hip_y)

                # Evaluate spine alignment metrics
                torso_angle = calculate_torso_angle(current_shoulder, current_hip)

                # Evaluate velocity metrics
                is_falling_fast = False
                if previous_nose_y is not None:
                    nose_delta_y = nose.y - previous_nose_y
                    if nose_delta_y > 0.05: 
                        is_falling_fast = True

                previous_nose_y = nose.y

                # Process state heuristic rules
                if torso_angle < 35.0:
                    status_text = "CRITICAL: Worker Down / Fall Detected"
                    status_color = (0, 0, 255) 
                    print(f"Warning at Frame {frame_idx}: Spine angle fell to {torso_angle:.1f} degrees.")
                elif is_falling_fast and torso_angle < 50.0:
                    status_text = "DANGER: High Velocity Drop"
                    status_color = (0, 165, 255) 
                    print(f"Warning at Frame {frame_idx}: Fast downward velocity detected.")

            # Overlay monitoring banner onto graphic frame window
            cv2.rectangle(frame, (0, 0), (w_img, 50), (0, 0, 0), -1)
            cv2.putText(
                frame, 
                status_text, 
                (15, 33), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, 
                status_color, 
                2, 
                cv2.LINE_AA
            )

            cv2.imshow(window_name, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nTracking execution loop closed safely.")

if __name__ == '__main__':
    main()