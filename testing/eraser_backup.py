
import cv2
import mediapipe as mp
import numpy as np
import time

# -----------------------------
# 1. MEDIAPIPE INITIALIZATION
# -----------------------------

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

# -----------------------------
# 2. CANVAS SETTINGS
# -----------------------------

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 600

canvas = np.ones(
    (CANVAS_HEIGHT, CANVAS_WIDTH, 3),
    dtype=np.uint8
) * 255

# Paint colors (BGR format)
colors = {
    ord('1'): ("Blue", (255, 0, 0)),
    ord('2'): ("Red", (0, 0, 255)),
    ord('3'): ("Green", (0, 255, 0)),
    ord('4'): ("Yellow", (0, 255, 255)),
    ord('5'): ("Purple", (255, 0, 255)),
    ord('6'): ("Black", (0, 0, 0))
}

color_name = "Blue"
paint_color = colors[ord('1')][1]

# Brush settings
brush_size = 8
MIN_BRUSH_SIZE = 2
MAX_BRUSH_SIZE = 40

# Eraser settings
eraser_mode = False

# Previous fingertip position
previous_point = None

# -----------------------------
# 3. WEBCAM INITIALIZATION
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit

start_time = time.time()

# -----------------------------
# 4. HAND DETECTION
# -----------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(
            (time.time() - start_time) * 1000
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        status = "NO HAND DETECTED"

        # -----------------------------
        # 5. FINGER TRACKING
        # -----------------------------

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            index_tip = hand[8]
            index_pip = hand[6]

            finger_distance = (
                index_pip.y - index_tip.y
            )

            painting = finger_distance > 0.08

            if painting:
                status = "ERASING" if eraser_mode else "PAINTING"
            else:
                status = "STOPPED"

            x = int(index_tip.x * width)
            y = int(index_tip.y * height)

            paint_x = int(
                index_tip.x * CANVAS_WIDTH
            )

            paint_y = int(
                index_tip.y * CANVAS_HEIGHT
            )

            current_point = (paint_x, paint_y)

            # Fingertip cursor
            cv2.circle(
                frame,
                (x, y),
                12,
                (0, 0, 255),
                -1
            )

            # -----------------------------
            # 6. PAINTING AND ERASING
            # -----------------------------

            if painting:

                if eraser_mode:
                    current_color = (255, 255, 255)
                    current_size = brush_size * 3
                else:
                    current_color = paint_color
                    current_size = brush_size

                if previous_point is not None:

                    cv2.line(
                        canvas,
                        previous_point,
                        current_point,
                        current_color,
                        current_size,
                        cv2.LINE_AA
                    )

                cv2.circle(
                    canvas,
                    current_point,
                    max(1, current_size // 2),
                    current_color,
                    -1,
                    cv2.LINE_AA
                )

                previous_point = current_point

            else:
                previous_point = None

        else:
            previous_point = None

        # -----------------------------
        # 7. DISPLAY INFORMATION
        # -----------------------------

        mode_text = "ERASER" if eraser_mode else "PAINT"

        cv2.putText(
            frame,
            status,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Color: " + color_name,
            (30, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Mode: " + mode_text,
            (30, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Brush Size: " + str(brush_size),
            (30, 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("AI Hand Tracking", frame)
        cv2.imshow("Virtual Spray Painter", canvas)

        # -----------------------------
        # 8. KEYBOARD CONTROLS
        # -----------------------------

        key = cv2.waitKey(1) & 0xFF

        # Change colors
        if key in colors:

            color_name, paint_color = colors[key]
            print("Selected color:", color_name)
            previous_point = None

        # Increase brush size
        elif key in (ord('+'), ord('=')):

            brush_size = min(
                brush_size + 2,
                MAX_BRUSH_SIZE
            )
            print("Brush size:", brush_size)

        # Decrease brush size
        elif key in (ord('-'), ord('_')):

            brush_size = max(
                brush_size - 2,
                MIN_BRUSH_SIZE
            )
            print("Brush size:", brush_size)

        # Enable eraser
        elif key == ord('e'):

            eraser_mode = True
            previous_point = None
            print("Eraser mode ON")

        # Enable painting
        elif key == ord('p'):

            eraser_mode = False
            previous_point = None
            print("Paint mode ON")

        # Clear canvas
        elif key == ord('c'):

            canvas[:] = 255
            previous_point = None
            print("Canvas cleared!")

        # Quit
        elif key == ord('q'):
            break

# -----------------------------
# 9. CLOSE APPLICATION
# -----------------------------

cap.release()
cv2.destroyAllWindows()

print("Virtual Spray Painter closed.")
