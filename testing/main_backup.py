
import cv2
import mediapipe as mp
import numpy as np
import time

# MediaPipe setup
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

# Create white painting canvas
canvas = np.ones((600, 900, 3), dtype=np.uint8) * 255

# Start webcam
cap = cv2.VideoCapture(0)

start_time = time.time()

with HandLandmarker.create_from_options(options) as landmarker:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        # Convert image to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int((time.time() - start_time) * 1000)

        # Detect hand
        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            # Index finger tip
            index_tip = hand[8]

            x = int(index_tip.x * width)
            y = int(index_tip.y * height)

            # Map finger position to canvas
            paint_x = int(index_tip.x * 900)
            paint_y = int(index_tip.y * 600)

            # Spray paint particles
            for _ in range(35):

                spray_x = int(
                    np.random.normal(paint_x, 18)
                )

                spray_y = int(
                    np.random.normal(paint_y, 18)
                )

                if 0 <= spray_x < 900 and 0 <= spray_y < 600:

                    cv2.circle(
                        canvas,
                        (spray_x, spray_y),
                        2,
                        (255, 0, 0),
                        -1
                    )

            # Show finger position on webcam
            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 0, 255),
                -1
            )

        cv2.imshow("AI Hand Tracking", frame)
        cv2.imshow("Virtual Spray Painting Canvas", canvas)

        key = cv2.waitKey(1) & 0xFF

        # Clear canvas
        if key == ord('c'):
            canvas[:] = 255

        # Quit
        elif key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
