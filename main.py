import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque
from datetime import datetime

# =============================
# SETTINGS
# =============================

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 600

MODEL_PATH = "hand_landmarker.task"

# Gesture stability settings
GESTURE_HISTORY_LENGTH = 9
GESTURE_CONFIRM_FRAMES = 7
BRUSH_SWITCH_COOLDOWN = 1.0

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

keyboard_tool_mode = "PAINT"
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

# Gesture state
gesture_history = deque(maxlen=GESTURE_HISTORY_LENGTH)
stable_gesture = "NEUTRAL"
previous_stable_gesture = "NEUTRAL"
open_palm_latched = False
last_brush_switch_time = 0.0

# Smoothed pinch measurement
smoothed_pinch_ratio = None

# Cursor smoothing: reduces MediaPipe landmark jitter while keeping
# faster hand movements responsive.
CURSOR_MIN_CUTOFF = 1.3
CURSOR_BETA = 0.015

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

    x1 = max(0, x - radius)
    y1 = max(0, y - radius)

    x2 = min(CANVAS_WIDTH, x + radius + 1)
    y2 = min(CANVAS_HEIGHT, y + radius + 1)

    if x2 <= x1 or y2 <= y1:
        return

    yy, xx = np.mgrid[y1:y2, x1:x2]

    distance_squared = (
        (xx - x) ** 2 +
        (yy - y) ** 2
    )

    sigma = max(2, size * 0.8)

    mask = np.exp(
        -distance_squared / (2 * sigma ** 2)
    )

    mask = (mask * 0.16).astype(np.float32)

    region = canvas[y1:y2, x1:x2].astype(np.float32)

    color_array = np.array(
        color,
        dtype=np.float32
    )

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
# CURSOR SMOOTHING
# =============================

class OneEuroFilter:
    """
    Adaptive low-pass filter for hand cursor coordinates.
    Smooths small tracking jitters but becomes more responsive
    when the hand moves quickly.
    """

    def __init__(self, min_cutoff=1.3, beta=0.015, derivative_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff

        self.previous_raw = None
        self.previous_filtered = None
        self.previous_derivative = 0.0
        self.previous_time = None

    @staticmethod
    def alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.previous_raw = None
        self.previous_filtered = None
        self.previous_derivative = 0.0
        self.previous_time = None

    def filter(self, value, timestamp):
        if self.previous_time is None:
            self.previous_raw = float(value)
            self.previous_filtered = float(value)
            self.previous_time = timestamp
            return int(round(value))

        dt = max(0.001, timestamp - self.previous_time)

        raw_derivative = (value - self.previous_raw) / dt
        derivative_alpha = self.alpha(self.derivative_cutoff, dt)

        filtered_derivative = (
            derivative_alpha * raw_derivative
            + (1.0 - derivative_alpha) * self.previous_derivative
        )

        cutoff = self.min_cutoff + self.beta * abs(filtered_derivative)
        value_alpha = self.alpha(cutoff, dt)

        filtered_value = (
            value_alpha * value
            + (1.0 - value_alpha) * self.previous_filtered
        )

        self.previous_raw = float(value)
        self.previous_filtered = filtered_value
        self.previous_derivative = filtered_derivative
        self.previous_time = timestamp

        return int(round(filtered_value))


# =============================
# GESTURE RECOGNITION
# =============================

def landmark_distance(point_a, point_b):
    """3D distance between two MediaPipe hand landmarks."""
    return math.sqrt(
        (point_a.x - point_b.x) ** 2
        + (point_a.y - point_b.y) ** 2
        + (point_a.z - point_b.z) ** 2
    )


def detect_gestures(hand):
    """
    Detect gestures using distances rather than checking whether
    fingertips are above/below joints on the image.

    This makes open-palm and fist detection less dependent on
    whether the hand is tilted or rotated in the camera image.
    """

    thumb_tip = hand[4]
    index_tip = hand[8]

    wrist = hand[0]
    middle_mcp = hand[9]

    pinch_distance = landmark_distance(
        thumb_tip,
        index_tip
    )

    hand_scale = landmark_distance(
        wrist,
        middle_mcp
    )

    if hand_scale < 0.0001:
        pinch_ratio = 999.0
    else:
        pinch_ratio = pinch_distance / hand_scale

    # Index, middle, ring and pinky fingers.
    finger_pairs = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    extended_fingers = 0
    folded_fingers = 0

    for tip_index, pip_index in finger_pairs:

        tip_distance = landmark_distance(
            hand[tip_index],
            wrist
        )

        pip_distance = landmark_distance(
            hand[pip_index],
            wrist
        )

        # Compare distances from the wrist, not vertical image position.
        if tip_distance > pip_distance * 1.12:
            extended_fingers += 1

        elif tip_distance < pip_distance * 0.92:
            folded_fingers += 1

    # A pinch must not be mistaken for a fist.
    is_pinching = pinch_ratio < 0.32

    open_palm = (
        extended_fingers >= 4
        and pinch_ratio > 0.42
    )

    closed_fist = (
        folded_fingers >= 4
        and not is_pinching
        and pinch_ratio > 0.35
    )

    return pinch_ratio, open_palm, closed_fist


def update_stable_gesture(raw_gesture):
    """
    Require a gesture to appear in most recent frames before accepting it.
    One or two incorrect MediaPipe frames will not change the tool.
    """

    global stable_gesture
    global previous_stable_gesture

    gesture_history.append(raw_gesture)

    counts = {
        "OPEN_PALM": 0,
        "FIST": 0,
        "PINCH": 0,
        "NEUTRAL": 0
    }

    for gesture in gesture_history:
        counts[gesture] += 1

    confirmed_gesture = max(
        counts,
        key=counts.get
    )

    if counts[confirmed_gesture] >= GESTURE_CONFIRM_FRAMES:
        previous_stable_gesture = stable_gesture
        stable_gesture = confirmed_gesture

    return stable_gesture


# =============================
# START CAMERA
# =============================

cursor_filter_x = OneEuroFilter(
    min_cutoff=CURSOR_MIN_CUTOFF,
    beta=CURSOR_BETA
)

cursor_filter_y = OneEuroFilter(
    min_cutoff=CURSOR_MIN_CUTOFF,
    beta=CURSOR_BETA
)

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
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6
)

print("DIGITAL SPRAY CAN STARTED!")
print("Pinch = Paint")
print("Open Palm = Next Brush")
print("Closed Fist = Eraser")

# =============================
# MAIN LOOP
# =============================

start_time = time.perf_counter()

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

        timestamp_ms = int(
            (time.perf_counter() - start_time) * 1000
        )

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        hand_detected = False
        painting = False
        current_point = None

        gesture_name = "NO HAND"

        # -------------------------
        # HAND TRACKING
        # -------------------------

        if result.hand_landmarks:

            hand_detected = True

            hand = result.hand_landmarks[0]

            index_tip = hand[8]

            raw_x = int(index_tip.x * CANVAS_WIDTH)
            raw_y = int(index_tip.y * CANVAS_HEIGHT)

            raw_x = max(0, min(CANVAS_WIDTH - 1, raw_x))
            raw_y = max(0, min(CANVAS_HEIGHT - 1, raw_y))

            # Smooth the cursor coordinates before using them for painting
            # or erasing. This reduces the small frame-to-frame jumps from
            # hand landmark detection.
            cursor_time = time.perf_counter()

            x = cursor_filter_x.filter(raw_x, cursor_time)
            y = cursor_filter_y.filter(raw_y, cursor_time)

            x = max(0, min(CANVAS_WIDTH - 1, x))
            y = max(0, min(CANVAS_HEIGHT - 1, y))

            current_point = (x, y)

            pinch_ratio, open_palm, closed_fist = detect_gestures(hand)

            # Smooth the pinch measurement to reduce single-frame changes.
            if smoothed_pinch_ratio is None:
                smoothed_pinch_ratio = pinch_ratio
            else:
                smoothed_pinch_ratio = (
                    0.65 * smoothed_pinch_ratio
                    + 0.35 * pinch_ratio
                )

            # Determine the raw gesture for this frame.
            # Use the current (unsmoothed) pinch ratio for release so drawing
            # stops immediately when the fingers separate.
            if open_palm:
                raw_gesture = "OPEN_PALM"

            elif closed_fist:
                raw_gesture = "FIST"

            elif (
                pinch_ratio < 0.30
                if not was_pinching
                else pinch_ratio < 0.43
            ):
                raw_gesture = "PINCH"

            else:
                raw_gesture = "NEUTRAL"

            # Confirm gesture starts with temporal filtering.
            current_gesture = update_stable_gesture(raw_gesture)

            # Pinch release is safety-critical for drawing: do not wait for
            # the 7-of-9 frame filter, or the cursor can keep spraying while
            # the user is trying to move to the next part of the drawing.
            if (
                was_pinching
                and raw_gesture == "NEUTRAL"
                and not open_palm
                and not closed_fist
            ):
                current_gesture = "NEUTRAL"
                stable_gesture = "NEUTRAL"
                gesture_history.clear()

            # -------------------------
            # OPEN PALM: CHANGE BRUSH
            # -------------------------

            if current_gesture == "OPEN_PALM":

                tool_mode = keyboard_tool_mode
                now = time.perf_counter()

                if (
                    not open_palm_latched
                    and now - last_brush_switch_time >= BRUSH_SWITCH_COOLDOWN
                ):

                    brush_index = (
                        brush_index + 1
                    ) % len(brush_modes)

                    brush_mode = brush_modes[brush_index]

                    last_brush_switch_time = now
                    open_palm_latched = True

                    print("Gesture detected: OPEN PALM")
                    print("Brush changed to:", brush_mode)

                painting = False
                previous_point = None
                was_pinching = False
                gesture_name = "OPEN PALM: CHANGE BRUSH"

            # -------------------------
            # CLOSED FIST: ERASER
            # -------------------------

            elif current_gesture == "FIST":

                tool_mode = "ERASER"
                painting = False
                was_pinching = False
                gesture_name = "FIST: ERASER"

                # Actually erase while the fist moves.
                # Use the tracked index fingertip as the eraser cursor.
                erase_point(
                    canvas,
                    previous_point,
                    current_point
                )

                # Keep the previous position so the eraser draws
                # a continuous path instead of separate circles.
                previous_point = current_point

            # -------------------------
            # PINCH: PAINT
            # -------------------------

            elif current_gesture == "PINCH":

                tool_mode = keyboard_tool_mode
                painting = True
                was_pinching = True
                gesture_name = "PINCH: PAINTING"

                draw_between_points(
                    canvas,
                    previous_point,
                    current_point
                )

                previous_point = current_point

            # -------------------------
            # NEUTRAL: NO DRAWING
            # -------------------------

            else:

                tool_mode = keyboard_tool_mode
                painting = False
                was_pinching = False
                previous_point = None
                gesture_name = "HAND DETECTED"

                # A confirmed neutral hand position rearms the open-palm gesture.
                open_palm_latched = False

            # Camera cursor
            camera_x = int((x / CANVAS_WIDTH) * CAMERA_WIDTH)
            camera_y = int((y / CANVAS_HEIGHT) * CAMERA_HEIGHT)

            cv2.circle(
                frame,
                (camera_x, camera_y),
                10,
                (0, 0, 255),
                -1
            )

            # Show the measured pinch ratio for troubleshooting.
            cv2.putText(
                frame,
                f"Pinch ratio: {smoothed_pinch_ratio:.2f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2
            )

        else:

            previous_point = None
            was_pinching = False
            smoothed_pinch_ratio = None

            cursor_filter_x.reset()
            cursor_filter_y.reset()

            gesture_history.clear()
            stable_gesture = "NEUTRAL"
            previous_stable_gesture = "NEUTRAL"

            open_palm_latched = False
            tool_mode = keyboard_tool_mode

        # -------------------------
        # CAMERA STATUS
        # -------------------------

        cv2.putText(
            frame,
            gesture_name,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Hand Tracking Camera",
            frame
        )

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

        elif key in [
            ord('1'), ord('2'), ord('3'),
            ord('4'), ord('5'), ord('6')
        ]:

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

            keyboard_tool_mode = "ERASER"
            tool_mode = "ERASER"
            previous_point = None

        elif key == ord('p'):

            keyboard_tool_mode = "PAINT"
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
