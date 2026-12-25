
import cv2
import mediapipe as mp
import time

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

# Start webcam
cap = cv2.VideoCapture(0)

with HandLandmarker.create_from_options(options) as landmarker:

    start_time = time.time()

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        # Convert frame to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int((time.time() - start_time) * 1000)

        # Detect hand
        result = landmarker.detect_for_video(mp_image, timestamp)

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            # Index finger tip is landmark 8
            index_tip = hand[8]

            x = int(index_tip.x * width)
            y = int(index_tip.y * height)

            # Draw cursor
            cv2.circle(frame, (x, y), 12, (0, 0, 255), -1)

            cv2.putText(
                frame,
                "Index Finger",
                (x + 15, y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("Virtual Spray Painter - Finger Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
