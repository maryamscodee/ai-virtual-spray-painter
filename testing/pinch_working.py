
import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime
import math

# -----------------------------
# PROJECT SETTINGS
# -----------------------------

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 600

MODEL_PATH = "hand_landmarker.task"

# -----------------------------
# COLOURS (BGR FORMAT)
# -----------------------------

colors = {
    "1": ("Blue", (255, 0, 0)),
    "2": ("Red", (0, 0, 255)),
    "3": ("Green", (0, 255, 0)),
    "4": ("Yellow", (0, 255, 255)),
    "5": ("Purple", (255, 0, 255)),
    "6": ("Black", (0, 0, 0))
}

current_color = (255, 0, 0)
current_color_name = "Blue"

# -----------------------------
# BRUSH SETTINGS
# -----------------------------

spray_size = 20
MIN_SIZE = 5
MAX_SIZE = 45

eraser_size = 35

tool_mode = "SPRAY"

# -----------------------------
# CANVAS
# -----------------------------

canvas = np.ones(
    (CANVAS_HEIGHT, CANVAS_WIDTH, 3),
    dtype=np.uint8
) * 255

previous_point = None
was_pinching = False

# -----------------------------
# SPRAY FUNCTION
# -----------------------------

def spray_paint(canvas, center, color, size):

    x, y = center

    particle_count = 100

    offsets = np.random.normal(
        0,
        size * 0.55,
        (particle_count, 2)
    )

    radii = np.random.choice(
        [1, 2, 3],
        particle_count,
        p=[0.55, 0.35, 0.10]
    )

    for i in range(particle_count):

        px = int(x + offsets[i][0])
        py = int(y + offsets[i][1])

        radius = int(radii[i])

        if (
            0 <= px < CANVAS_WIDTH
            and 0 <= py < CANVAS_HEIGHT
        ):

            cv2.circle(
                canvas,
                (px, py),
                radius,
                color,
                -1
            )

# -----------------------------
# ERASE FUNCTION
# -----------------------------

def erase_point(canvas, point):

    cv2.circle(
        canvas,
        point,
        eraser_size,
        (255, 255, 255),
        -1
    )

# -----------------------------
# DRAW BETWEEN TWO POINTS
# -----------------------------

def draw_between_points(canvas, start, end):

    if start is None:
        points = [end]

    else:

        distance = math.dist(start, end)

        steps = max(
            1,
            int(distance / max(3, spray_size / 2))
        )

        points = []

        for i in range(steps + 1):

            t = i / steps

            x = int(
                start[0] + (end[0] - start[0]) * t
            )

            y = int(
                start[1] + (end[1] - start[1]) * t
            )

            points.append((x, y))

    for point in points:

        if tool_mode == "SPRAY":

            spray_paint(
                canvas,
                point,
                current_color,
                spray_size
            )

        elif tool_mode == "ERASER":

            erase_point(canvas, point)

# -----------------------------
# PINCH DETECTION
# -----------------------------

def detect_pinch(hand_landmarks):

    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]

    wrist = hand_landmarks[0]
    middle_mcp = hand_landmarks[9]

    pinch_distance = math.hypot(
        thumb_tip.x - index_tip.x,
        thumb_tip.y - index_tip.y
    )

    hand_scale = math.hypot(
        wrist.x - middle_mcp.x,
        wrist.y - middle_mcp.y
    )

    if hand_scale == 0:
        return False

    pinch_ratio = pinch_distance / hand_scale

    return pinch_ratio

# -----------------------------
# START WEBCAM
# -----------------------------

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():

    print("ERROR: Could not open webcam.")
    exit()

# -----------------------------
# MEDIAPIPE HAND TRACKING
# -----------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

print("DIGITAL SPRAY CAN STARTED!")
print("Pinch thumb and index finger to paint.")

# -----------------------------
# MAIN PROGRAM
# -----------------------------

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            print("Camera frame could not be read.")
            break

        # Mirror camera
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = landmarker.detect(mp_image)

        hand_detected = False
        painting = False
        current_point = None
        pinch_ratio = None

        # -----------------------------
        # PROCESS HAND
        # -----------------------------

        if result.hand_landmarks:

            hand_detected = True

            hand = result.hand_landmarks[0]

            # Index fingertip
            index_tip = hand[8]

            # Convert hand position to canvas coordinates
            x = int(index_tip.x * CANVAS_WIDTH)
            y = int(index_tip.y * CANVAS_HEIGHT)

            x = max(0, min(CANVAS_WIDTH - 1, x))
            y = max(0, min(CANVAS_HEIGHT - 1, y))

            current_point = (x, y)

            # Calculate pinch ratio
            pinch_ratio = detect_pinch(hand)

            # Hysteresis reduces accidental flickering
            if was_pinching:
                painting = pinch_ratio < 0.40
            else:
                painting = pinch_ratio < 0.32

            was_pinching = painting

            # Draw cursor on camera preview
            camera_x = int(index_tip.x * CAMERA_WIDTH)
            camera_y = int(index_tip.y * CAMERA_HEIGHT)

            cv2.circle(
                frame,
                (camera_x, camera_y),
                10,
                (0, 0, 255),
                -1
            )

            if painting:

                draw_between_points(
                    canvas,
                    previous_point,
                    current_point
                )

                previous_point = current_point

            else:

                previous_point = None

        else:

            previous_point = None
            was_pinching = False

        # -----------------------------
        # CAMERA INFORMATION
        # -----------------------------

        if hand_detected:

            if painting:
                status = "PINCH: PAINTING"
                status_color = (0, 255, 0)

            else:
                status = "RELEASED: NOT PAINTING"
                status_color = (0, 0, 255)

        else:

            status = "NO HAND DETECTED"
            status_color = (0, 165, 255)

        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            status_color,
            2
        )

        cv2.imshow("Hand Tracking Camera", frame)

        # -----------------------------
        # CANVAS INFORMATION
        # -----------------------------

        display_canvas = canvas.copy()

        cv2.putText(
            display_canvas,
            f"MODE: {tool_mode}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

        cv2.putText(
            display_canvas,
            f"COLOUR: {current_color_name}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            current_color,
            2
        )

        cv2.putText(
            display_canvas,
            f"SPRAY SIZE: {spray_size}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

        cv2.imshow("Digital Spray Can - Canvas", display_canvas)

        # -----------------------------
        # KEYBOARD CONTROLS
        # -----------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):

            break

        elif key in [ord('1'), ord('2'), ord('3'),
                     ord('4'), ord('5'), ord('6')]:

            current_color_name, current_color = colors[
                chr(key)
            ]

        elif key in [ord('+'), ord('=')]:

            spray_size = min(
                MAX_SIZE,
                spray_size + 3
            )

        elif key in [ord('-'), ord('_')]:

            spray_size = max(
                MIN_SIZE,
                spray_size - 3
            )

        elif key == ord('e'):

            tool_mode = "ERASER"
            previous_point = None

        elif key == ord('p'):

            tool_mode = "SPRAY"
            previous_point = None

        elif key == ord('c'):

            canvas[:] = 255
            previous_point = None

        elif key == ord('s'):

            filename = (
                "artwork_"
                + datetime.now().strftime("%Y%m%d_%H%M%S")
                + ".png"
            )

            cv2.imwrite(filename, canvas)

            print("Artwork saved:", filename)

# -----------------------------
# CLOSE PROGRAM
# -----------------------------

cap.release()
cv2.destroyAllWindows()

print("Digital Spray Can closed.")
