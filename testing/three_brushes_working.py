
import cv2
import mediapipe as mp
import numpy as np
import math
from datetime import datetime

# =============================
# SETTINGS
# =============================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 600

MODEL_PATH = "hand_landmarker.task"

# =============================
# COLOURS
# =============================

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

# =============================
# BRUSH SETTINGS
# =============================

brush_modes = ["SPRAY", "INK", "DIFFUSE"]

brush_index = 0
brush_mode = brush_modes[brush_index]

brush_size = 20

MIN_SIZE = 5
MAX_SIZE = 45

eraser_size = 35

tool_mode = "PAINT"

# =============================
# CANVAS
# =============================

canvas = np.ones(
    (CANVAS_HEIGHT, CANVAS_WIDTH, 3),
    dtype=np.uint8
) * 255

previous_point = None
was_pinching = False

# =============================
# SPRAY BRUSH
# =============================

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

        if 0 <= px < CANVAS_WIDTH and 0 <= py < CANVAS_HEIGHT:

            cv2.circle(
                canvas,
                (px, py),
                radius,
                color,
                -1
            )

# =============================
# INK BRUSH
# =============================

def ink_paint(canvas, start, end, color, size):

    if start is None:

        cv2.circle(
            canvas,
            end,
            max(1, size // 2),
            color,
            -1,
            cv2.LINE_AA
        )

    else:

        cv2.line(
            canvas,
            start,
            end,
            color,
            size,
            cv2.LINE_AA
        )

        cv2.circle(
            canvas,
            end,
            max(1, size // 2),
            color,
            -1,
            cv2.LINE_AA
        )

# =============================
# DIFFUSE BRUSH
# =============================

def diffuse_paint(canvas, center, color, size):

    x, y = center

    radius = size * 2

    # Limit brush region to canvas boundaries
    x1 = max(0, x - radius)
    y1 = max(0, y - radius)

    x2 = min(CANVAS_WIDTH, x + radius + 1)
    y2 = min(CANVAS_HEIGHT, y + radius + 1)

    region_width = x2 - x1
    region_height = y2 - y1

    if region_width <= 0 or region_height <= 0:
        return

    # Create a soft circular mask
    yy, xx = np.mgrid[
        y1:y2,
        x1:x2
    ]

    distance_squared = (
        (xx - x) ** 2 +
        (yy - y) ** 2
    )

    sigma = max(2, size * 0.8)

    mask = np.exp(
        -distance_squared / (2 * sigma ** 2)
    )

    mask = (mask * 0.16).astype(np.float32)

    # Extract canvas region
    region = canvas[y1:y2, x1:x2].astype(np.float32)

    # Convert colour to array
    color_array = np.array(
        color,
        dtype=np.float32
    )

    # Blend paint with canvas
    for channel in range(3):

        region[:, :, channel] = (
            region[:, :, channel] * (1 - mask)
            + color_array[channel] * mask
        )

    canvas[y1:y2, x1:x2] = np.clip(
        region,
        0,
        255
    ).astype(np.uint8)

# =============================
# ERASER
# =============================

def erase_point(canvas, start, end):

    if start is None:
        start = end

    cv2.line(
        canvas,
        start,
        end,
        (255, 255, 255),
        eraser_size,
        cv2.LINE_AA
    )

    cv2.circle(
        canvas,
        end,
        eraser_size // 2,
        (255, 255, 255),
        -1
    )

# =============================
# DRAW BETWEEN POINTS
# =============================

def draw_between_points(canvas, start, end):

    if tool_mode == "ERASER":

        erase_point(canvas, start, end)
        return

    if brush_mode == "INK":

        ink_paint(
            canvas,
            start,
            end,
            current_color,
            brush_size
        )

        return

    if start is None:

        points = [end]

    else:

        distance = math.dist(start, end)

        steps = max(
            1,
            int(distance / max(3, brush_size / 2))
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

        if brush_mode == "SPRAY":

            spray_paint(
                canvas,
                point,
                current_color,
                brush_size
            )

        elif brush_mode == "DIFFUSE":

            diffuse_paint(
                canvas,
                point,
                current_color,
                brush_size
            )

# =============================
# PINCH DETECTION
# =============================

def detect_pinch(hand):

    thumb_tip = hand[4]
    index_tip = hand[8]

    wrist = hand[0]
    middle_mcp = hand[9]

    pinch_distance = math.hypot(
        thumb_tip.x - index_tip.x,
        thumb_tip.y - index_tip.y
    )

    hand_scale = math.hypot(
        wrist.x - middle_mcp.x,
        wrist.y - middle_mcp.y
    )

    if hand_scale == 0:
        return 999

    return pinch_distance / hand_scale

# =============================
# START CAMERA
# =============================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

if not cap.isOpened():

    print("ERROR: Webcam could not open.")
    exit()

# =============================
# MEDIAPIPE
# =============================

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
print("Pinch your thumb and index finger to paint.")

# =============================
# MAIN LOOP
# =============================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            break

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

        # -------------------------
        # HAND TRACKING
        # -------------------------

        if result.hand_landmarks:

            hand_detected = True

            hand = result.hand_landmarks[0]

            index_tip = hand[8]

            x = int(index_tip.x * CANVAS_WIDTH)
            y = int(index_tip.y * CANVAS_HEIGHT)

            x = max(0, min(CANVAS_WIDTH - 1, x))
            y = max(0, min(CANVAS_HEIGHT - 1, y))

            current_point = (x, y)

            pinch_ratio = detect_pinch(hand)

            if was_pinching:
                painting = pinch_ratio < 0.40
            else:
                painting = pinch_ratio < 0.32

            was_pinching = painting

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

        # -------------------------
        # CAMERA STATUS
        # -------------------------

        if not hand_detected:
            status = "NO HAND DETECTED"

        elif painting:
            status = "PINCH: PAINTING"

        else:
            status = "RELEASED: NOT PAINTING"

        cv2.putText(
            frame,
            status,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0) if painting else (0, 0, 255),
            2
        )

        cv2.imshow("Hand Tracking Camera", frame)

        # -------------------------
        # CANVAS DISPLAY
        # -------------------------

        display_canvas = canvas.copy()

        cv2.putText(
            display_canvas,
            f"BRUSH: {brush_mode}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            2
        )

        cv2.putText(
            display_canvas,
            f"TOOL: {tool_mode}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

        cv2.putText(
            display_canvas,
            f"COLOUR: {current_color_name}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            current_color,
            2
        )

        cv2.putText(
            display_canvas,
            f"SIZE: {brush_size}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2
        )

        cv2.imshow(
            "Digital Spray Can - Canvas",
            display_canvas
        )

        # -------------------------
        # KEYBOARD CONTROLS
        # -------------------------

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('b'):

            brush_index = (
                brush_index + 1
            ) % len(brush_modes)

            brush_mode = brush_modes[brush_index]

            previous_point = None

            print("Brush changed to:", brush_mode)

        elif key in [ord('1'), ord('2'), ord('3'),
                     ord('4'), ord('5'), ord('6')]:

            current_color_name, current_color = colors[
                chr(key)
            ]

            print("Colour:", current_color_name)

        elif key in [ord('+'), ord('=')]:

            brush_size = min(
                MAX_SIZE,
                brush_size + 3
            )

        elif key in [ord('-'), ord('_')]:

            brush_size = max(
                MIN_SIZE,
                brush_size - 3
            )

        elif key == ord('e'):

            tool_mode = "ERASER"
            previous_point = None

        elif key == ord('p'):

            tool_mode = "PAINT"
            brush_index = 0
            brush_mode = "SPRAY"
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

# =============================
# CLOSE
# =============================

cap.release()
cv2.destroyAllWindows()

print("Digital Spray Can closed.")
