
import cv2
import mediapipe as mp
import numpy as np
import time
import random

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

# Six paint colors (BGR format)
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

# Spray settings
spray_size = 20
MIN_SPRAY_SIZE = 5
MAX_SPRAY_SIZE = 45
spray_density = 100

# Eraser settings
eraser_mode = False
eraser_size = 35

# Previous fingertip position
previous_point = None

# -----------------------------
# 3. SPRAY PAINT FUNCTION
# -----------------------------

def spray_paint(canvas, center, color, size):

    center_x, center_y = center

    for _ in range(spray_density):

        spray_x = int(
            np.random.normal(
                center_x,
                size * 0.55
            )
        )

        spray_y = int(
            np.random.normal(
                center_y,
                size * 0.55
            )
        )

        if (
            0 <= spray_x < CANVAS_WIDTH
            and 0 <= spray_y < CANVAS_HEIGHT
        ):

            dot_size = random.choices(
                [1, 2, 3],
                weights=[55, 35, 10]
            )[0]

            cv2.circle(
                canvas,
                (spray_x, spray_y),
                dot_size,
                color,
                -1,
                cv2.LINE_AA
            )


# -----------------------------
# 4. WEBCAM INITIALIZATION
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    raise SystemExit

start_time = time.time()

# -----------------------------
# 5. HAND DETECTION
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
        # 6. FINGER TRACKING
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
                status = (
                    "ERASING"
                    if eraser_mode
                    else "SPRAY PAINTING"
                )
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
            # 7. SPRAY PAINTING AND ERASING
            # -----------------------------

            if painting:

                if eraser_mode:

                    if previous_point is not None:

                        cv2.line(
                            canvas,
                            previous_point,
                            current_point,
                            (255, 255, 255),
                            eraser_size,
                            cv2.LINE_AA
                        )

                    cv2.circle(
                        canvas,
                        current_point,
                        eraser_size // 2,
                        (255, 255, 255),
                        -1
                    )

                else:

                    if previous_point is not None:

                        distance = np.linalg.norm(
                            np.array(current_point)
                            - np.array(previous_point)
                        )

                        steps = max(
                            1,
                            int(distance / max(3, spray_size / 2))
                        )

                        for i in range(steps + 1):

                            t = i / steps

                            point_x = int(
                                previous_point[0]
                                + t * (
                                    current_point[0]
                                    - previous_point[0]
                                )
                            )

                            point_y = int(
                                previous_point[1]
                                + t * (
                                    current_point[1]
                                    - previous_point[1]
                                )
                            )

                            spray_paint(
                                canvas,
                                (point_x, point_y),
                                paint_color,
                                spray_size
                            )

                    else:

                        spray_paint(
                            canvas,
                            current_point,
                            paint_color,
                            spray_size
                        )

                previous_point = current_point

            else:
                previous_point = None

        else:
            previous_point = None

        # -----------------------------
        # 8. DISPLAY INFORMATION
        # -----------------------------

        mode_text = (
            "ERASER"
            if eraser_mode
            else "SPRAY PAINT"
        )

        cv2.putText(
            frame,
            status,
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Color: " + color_name,
            (25, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Mode: " + mode_text,
            (25, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Spray Size: " + str(spray_size),
            (25, 155),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow("AI Hand Tracking", frame)
        cv2.imshow("Virtual Spray Painter", canvas)

        # -----------------------------
        # 9. KEYBOARD CONTROLS
        # -----------------------------

        key = cv2.waitKey(1) & 0xFF

        # Change colors
        if key in colors:

            color_name, paint_color = colors[key]
            previous_point = None

            print("Selected color:", color_name)

        # Increase spray size
        elif key in (ord('+'), ord('=')):

            spray_size = min(
                spray_size + 3,
                MAX_SPRAY_SIZE
            )

            print("Spray size:", spray_size)

        # Decrease spray size
        elif key in (ord('-'), ord('_')):

            spray_size = max(
                spray_size - 3,
                MIN_SPRAY_SIZE
            )

            print("Spray size:", spray_size)

        # Enable eraser
        elif key == ord('e'):

            eraser_mode = True
            previous_point = None
            print("Eraser mode ON")

        # Enable painting
        elif key == ord('p'):

            eraser_mode = False
            previous_point = None
            print("Spray painting mode ON")

        # Clear canvas
        elif key == ord('c'):

            canvas[:] = 255
            previous_point = None
            print("Canvas cleared!")

        # Save artwork
        elif key == ord('s'):

            filename = (
                "artwork_"
                + time.strftime("%Y%m%d_%H%M%S")
                + ".png"
            )

            saved = cv2.imwrite(filename, canvas)

            if saved:
                print("Artwork saved successfully:", filename)
            else:
                print("Error: Could not save artwork.")

        # Quit
        elif key == ord('q'):
            break

# -----------------------------
# 10. CLOSE APPLICATION
# -----------------------------

cap.release()
cv2.destroyAllWindows()

print("Virtual Spray Painter closed.")
