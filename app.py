import cv2
import mediapipe as mp
import numpy as np
import math
import time
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import streamlit as st
from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase


# ============================================================
# PAGE AND PROJECT SETTINGS
# ============================================================

st.set_page_config(
    page_title="AI Virtual Spray Painter",
    page_icon="🎨",
    layout="wide"
)

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

CANVAS_WIDTH = 900
CANVAS_HEIGHT = 600

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"

GESTURE_HISTORY_LENGTH = 9
GESTURE_CONFIRM_FRAMES = 7
BRUSH_SWITCH_COOLDOWN = 1.0

COLORS = {
    "Blue": (255, 0, 0),
    "Red": (0, 0, 255),
    "Green": (0, 255, 0),
    "Yellow": (0, 255, 255),
    "Purple": (255, 0, 255),
    "Black": (0, 0, 0),
}

BRUSH_MODES = ["SPRAY", "INK", "DIFFUSE"]


# ============================================================
# CURSOR SMOOTHING (ONE EURO FILTER)
# ============================================================

class OneEuroFilter:
    def __init__(
        self,
        min_cutoff=1.3,
        beta=0.015,
        derivative_cutoff=1.0
    ):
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

        raw_derivative = (
            value - self.previous_raw
        ) / dt

        derivative_alpha = self.alpha(
            self.derivative_cutoff,
            dt
        )

        filtered_derivative = (
            derivative_alpha * raw_derivative
            + (1.0 - derivative_alpha) * self.previous_derivative
        )

        cutoff = (
            self.min_cutoff
            + self.beta * abs(filtered_derivative)
        )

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


# ============================================================
# GESTURE RECOGNITION
# ============================================================

def landmark_distance(point_a, point_b):
    return math.sqrt(
        (point_a.x - point_b.x) ** 2
        + (point_a.y - point_b.y) ** 2
        + (point_a.z - point_b.z) ** 2
    )


def detect_gestures(hand):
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

    pinch_ratio = (
        pinch_distance / hand_scale
        if hand_scale >= 0.0001
        else 999.0
    )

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

        if tip_distance > pip_distance * 1.12:
            extended_fingers += 1

        elif tip_distance < pip_distance * 0.92:
            folded_fingers += 1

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


# ============================================================
# STREAMLIT WEBRTC VIDEO PROCESSOR
# ============================================================

class PainterProcessor(VideoProcessorBase):

    def __init__(self):
        self.lock = threading.RLock()

        self.canvas = np.ones(
            (CANVAS_HEIGHT, CANVAS_WIDTH, 3),
            dtype=np.uint8
        ) * 255

        self.brush_mode = "SPRAY"
        self.color_name = "Blue"
        self.current_color = COLORS["Blue"]

        self.brush_size = 20
        self.eraser_size = 35
        self.tool_mode = "PAINT"

        self.previous_point = None
        self.was_pinching = False

        self.gesture_history = deque(
            maxlen=GESTURE_HISTORY_LENGTH
        )

        self.stable_gesture = "NEUTRAL"
        self.open_palm_latched = False
        self.last_brush_switch_time = 0.0

        self.smoothed_pinch_ratio = None

        self.cursor_filter_x = OneEuroFilter()
        self.cursor_filter_y = OneEuroFilter()

        self.landmarker = None

        self.start_time = time.perf_counter()
        self.last_timestamp_ms = 0

        self.status = "Show your hand to the camera"
        self.last_error = None

        if not MODEL_PATH.is_file():
            self.last_error = (
                f"Model file not found: {MODEL_PATH.name}. "
                "Make sure hand_landmarker.task is in "
                "the same folder as app.py."
            )
            return

        try:
            base_options = mp.tasks.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            )

            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )

            self.landmarker = (
                mp.tasks.vision.HandLandmarker
                .create_from_options(options)
            )

        except Exception as exc:
            self.last_error = (
                f"Could not initialize MediaPipe: {exc}"
            )

    # --------------------------------------------------------
    # CONTROLS
    # --------------------------------------------------------

    def set_controls(
        self,
        brush_mode,
        color_name,
        brush_size,
        eraser_size
    ):
        with self.lock:

            if brush_mode != self.brush_mode:
                self.previous_point = None

            self.brush_mode = brush_mode
            self.color_name = color_name
            self.current_color = COLORS[color_name]

            self.brush_size = int(brush_size)
            self.eraser_size = int(eraser_size)

    def clear_canvas(self):
        with self.lock:
            self.canvas[:] = 255
            self.previous_point = None

    def get_canvas(self):
        with self.lock:
            return self.canvas.copy()

    def get_status(self):
        with self.lock:
            return (
                self.status,
                self.last_error,
                self.brush_mode,
                self.color_name,
                self.tool_mode
            )

    def get_png_bytes(self):
        with self.lock:
            success, encoded = cv2.imencode(
                ".png",
                self.canvas
            )

            if success:
                return encoded.tobytes()

        return None

    # --------------------------------------------------------
    # SPRAY BRUSH
    # --------------------------------------------------------

    def _spray_paint(self, center):
        x, y = center

        particle_count = 100

        offsets = np.random.normal(
            0,
            self.brush_size * 0.55,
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

            if (
                0 <= px < CANVAS_WIDTH
                and 0 <= py < CANVAS_HEIGHT
            ):
                cv2.circle(
                    self.canvas,
                    (px, py),
                    int(radii[i]),
                    self.current_color,
                    -1
                )

    # --------------------------------------------------------
    # INK BRUSH
    # --------------------------------------------------------

    def _ink_paint(self, start, end):

        if start is None:

            cv2.circle(
                self.canvas,
                end,
                max(1, self.brush_size // 2),
                self.current_color,
                -1,
                cv2.LINE_AA
            )

        else:

            cv2.line(
                self.canvas,
                start,
                end,
                self.current_color,
                self.brush_size,
                cv2.LINE_AA
            )

            cv2.circle(
                self.canvas,
                end,
                max(1, self.brush_size // 2),
                self.current_color,
                -1,
                cv2.LINE_AA
            )

    # --------------------------------------------------------
    # DIFFUSE BRUSH
    # --------------------------------------------------------

    def _diffuse_paint(self, center):

        x, y = center

        radius = self.brush_size * 2

        x1 = max(0, x - radius)
        y1 = max(0, y - radius)

        x2 = min(
            CANVAS_WIDTH,
            x + radius + 1
        )

        y2 = min(
            CANVAS_HEIGHT,
            y + radius + 1
        )

        if x2 <= x1 or y2 <= y1:
            return

        yy, xx = np.mgrid[y1:y2, x1:x2]

        distance_squared = (
            (xx - x) ** 2
            + (yy - y) ** 2
        )

        sigma = max(
            2,
            self.brush_size * 0.8
        )

        mask = np.exp(
            -distance_squared / (2 * sigma ** 2)
        )

        mask = (mask * 0.16).astype(np.float32)

        region = self.canvas[
            y1:y2,
            x1:x2
        ].astype(np.float32)

        color_array = np.array(
            self.current_color,
            dtype=np.float32
        )

        for channel in range(3):

            region[:, :, channel] = (
                region[:, :, channel] * (1 - mask)
                + color_array[channel] * mask
            )

        self.canvas[
            y1:y2,
            x1:x2
        ] = np.clip(
            region,
            0,
            255
        ).astype(np.uint8)

    # --------------------------------------------------------
    # ERASER
    # --------------------------------------------------------

    def _erase_point(self, start, end):

        if start is None:
            start = end

        cv2.line(
            self.canvas,
            start,
            end,
            (255, 255, 255),
            self.eraser_size,
            cv2.LINE_AA
        )

        cv2.circle(
            self.canvas,
            end,
            self.eraser_size // 2,
            (255, 255, 255),
            -1
        )

    # --------------------------------------------------------
    # DRAWING
    # --------------------------------------------------------

    def _draw_between_points(self, start, end):

        if self.tool_mode == "ERASER":
            self._erase_point(start, end)
            return

        if self.brush_mode == "INK":
            self._ink_paint(start, end)
            return

        if start is None:
            points = [end]

        else:
            distance = math.dist(start, end)

            steps = max(
                1,
                int(distance / max(3, self.brush_size / 2))
            )

            points = []

            for i in range(steps + 1):

                t = i / steps

                x = int(
                    start[0]
                    + (end[0] - start[0]) * t
                )

                y = int(
                    start[1]
                    + (end[1] - start[1]) * t
                )

                points.append((x, y))

        for point in points:

            if self.brush_mode == "SPRAY":
                self._spray_paint(point)

            elif self.brush_mode == "DIFFUSE":
                self._diffuse_paint(point)

    # --------------------------------------------------------
    # GESTURE STABILITY
    # --------------------------------------------------------

    def _update_stable_gesture(self, raw_gesture):

        self.gesture_history.append(raw_gesture)

        counts = {
            "OPEN_PALM": 0,
            "FIST": 0,
            "PINCH": 0,
            "NEUTRAL": 0,
        }

        for gesture in self.gesture_history:
            counts[gesture] += 1

        confirmed = max(
            counts,
            key=counts.get
        )

        if counts[confirmed] >= GESTURE_CONFIRM_FRAMES:
            self.stable_gesture = confirmed

        return self.stable_gesture

    # --------------------------------------------------------
    # CREATE SIDE-BY-SIDE LIVE DISPLAY
    # --------------------------------------------------------

    def _create_combined_frame(self, camera_frame):

        camera_frame = cv2.resize(
            camera_frame,
            (CAMERA_WIDTH, CAMERA_HEIGHT)
        )

        canvas_preview_height = int(
            CAMERA_WIDTH * CANVAS_HEIGHT / CANVAS_WIDTH
        )

        canvas_preview = cv2.resize(
            self.canvas,
            (CAMERA_WIDTH, canvas_preview_height),
            interpolation=cv2.INTER_AREA
        )

        canvas_panel = np.ones(
            (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
            dtype=np.uint8
        ) * 255

        y_offset = (
            CAMERA_HEIGHT - canvas_preview_height
        ) // 2

        canvas_panel[
            y_offset:y_offset + canvas_preview_height,
            :
        ] = canvas_preview

        cv2.putText(
            camera_frame,
            "WEBCAM",
            (15, CAMERA_HEIGHT - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        cv2.putText(
            canvas_panel,
            "YOUR CANVAS",
            (15, CAMERA_HEIGHT - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            2
        )

        combined_frame = np.hstack(
            (camera_frame, canvas_panel)
        )

        return combined_frame

    # --------------------------------------------------------
    # MAIN VIDEO PROCESSING
    # --------------------------------------------------------

    def recv(self, video_frame):

        frame = video_frame.to_ndarray(
            format="bgr24"
        )

        frame = cv2.flip(frame, 1)

        if self.landmarker is None:

            message = (
                self.last_error
                or "MediaPipe is not ready."
            )

            cv2.putText(
                frame,
                message[:75],
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

            return VideoFrame.from_ndarray(
                frame,
                format="bgr24"
            )

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = int(
            (time.perf_counter() - self.start_time) * 1000
        )

        timestamp_ms = max(
            timestamp_ms,
            self.last_timestamp_ms + 1
        )

        self.last_timestamp_ms = timestamp_ms

        try:

            result = self.landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

        except Exception as exc:

            self.last_error = (
                f"Hand detection error: {exc}"
            )

            return VideoFrame.from_ndarray(
                frame,
                format="bgr24"
            )

        with self.lock:

            gesture_name = "NO HAND"

            if result.hand_landmarks:

                hand = result.hand_landmarks[0]

                index_tip = hand[8]

                raw_x = int(
                    index_tip.x * CANVAS_WIDTH
                )

                raw_y = int(
                    index_tip.y * CANVAS_HEIGHT
                )

                raw_x = max(
                    0,
                    min(CANVAS_WIDTH - 1, raw_x)
                )

                raw_y = max(
                    0,
                    min(CANVAS_HEIGHT - 1, raw_y)
                )

                cursor_time = time.perf_counter()

                x = self.cursor_filter_x.filter(
                    raw_x,
                    cursor_time
                )

                y = self.cursor_filter_y.filter(
                    raw_y,
                    cursor_time
                )

                x = max(
                    0,
                    min(CANVAS_WIDTH - 1, x)
                )

                y = max(
                    0,
                    min(CANVAS_HEIGHT - 1, y)
                )

                current_point = (x, y)

                pinch_ratio, open_palm, closed_fist = (
                    detect_gestures(hand)
                )

                if self.smoothed_pinch_ratio is None:

                    self.smoothed_pinch_ratio = pinch_ratio

                else:

                    self.smoothed_pinch_ratio = (
                        0.65 * self.smoothed_pinch_ratio
                        + 0.35 * pinch_ratio
                    )

                if open_palm:

                    raw_gesture = "OPEN_PALM"

                elif closed_fist:

                    raw_gesture = "FIST"

                elif (
                    pinch_ratio < 0.30
                    if not self.was_pinching
                    else pinch_ratio < 0.43
                ):

                    raw_gesture = "PINCH"

                else:

                    raw_gesture = "NEUTRAL"

                current_gesture = (
                    self._update_stable_gesture(
                        raw_gesture
                    )
                )

                if (
                    self.was_pinching
                    and raw_gesture == "NEUTRAL"
                    and not open_palm
                    and not closed_fist
                ):

                    current_gesture = "NEUTRAL"
                    self.stable_gesture = "NEUTRAL"
                    self.gesture_history.clear()

                # OPEN PALM: CHANGE BRUSH

                if current_gesture == "OPEN_PALM":

                    now = time.perf_counter()

                    if (
                        not self.open_palm_latched
                        and now - self.last_brush_switch_time
                        >= BRUSH_SWITCH_COOLDOWN
                    ):

                        current_index = BRUSH_MODES.index(
                            self.brush_mode
                        )

                        self.brush_mode = BRUSH_MODES[
                            (current_index + 1)
                            % len(BRUSH_MODES)
                        ]

                        self.last_brush_switch_time = now
                        self.open_palm_latched = True

                    self.tool_mode = "PAINT"
                    self.previous_point = None
                    self.was_pinching = False

                    gesture_name = (
                        "OPEN PALM: CHANGE BRUSH"
                    )

                # FIST: ERASE

                elif current_gesture == "FIST":

                    self.tool_mode = "ERASER"
                    self.was_pinching = False

                    self._erase_point(
                        self.previous_point,
                        current_point
                    )

                    self.previous_point = current_point

                    gesture_name = "FIST: ERASER"

                # PINCH: PAINT

                elif current_gesture == "PINCH":

                    self.tool_mode = "PAINT"
                    self.was_pinching = True

                    self._draw_between_points(
                        self.previous_point,
                        current_point
                    )

                    self.previous_point = current_point

                    gesture_name = "PINCH: PAINTING"

                # NEUTRAL

                else:

                    self.tool_mode = "PAINT"
                    self.was_pinching = False
                    self.previous_point = None
                    self.open_palm_latched = False

                    gesture_name = "HAND DETECTED"

                camera_x = int(
                    (x / CANVAS_WIDTH) * CAMERA_WIDTH
                )

                camera_y = int(
                    (y / CANVAS_HEIGHT) * CAMERA_HEIGHT
                )

                cv2.circle(
                    frame,
                    (camera_x, camera_y),
                    10,
                    (0, 0, 255),
                    -1
                )

                cv2.putText(
                    frame,
                    f"Pinch ratio: {self.smoothed_pinch_ratio:.2f}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2
                )

            else:

                self.previous_point = None
                self.was_pinching = False
                self.smoothed_pinch_ratio = None

                self.cursor_filter_x.reset()
                self.cursor_filter_y.reset()

                self.gesture_history.clear()
                self.stable_gesture = "NEUTRAL"

                self.open_palm_latched = False
                self.tool_mode = "PAINT"

            self.status = gesture_name

            cv2.putText(
                frame,
                gesture_name,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            # Combine webcam and canvas into one live frame.
            combined_frame = self._create_combined_frame(
                frame
            )

        return VideoFrame.from_ndarray(
            combined_frame,
            format="bgr24"
        )

    def __del__(self):

        try:

            if self.landmarker is not None:
                self.landmarker.close()

        except Exception:
            pass


# ============================================================
# STREAMLIT INTERFACE
# ============================================================

st.title("🎨 AI Virtual Spray Painter")

st.write(
    "Paint on a virtual canvas using hand gestures. "
    "Allow camera access when your browser asks."
)

with st.sidebar:

    st.header("Painting Controls")

    selected_brush = st.selectbox(
        "Brush style",
        BRUSH_MODES,
        index=0
    )

    selected_color = st.selectbox(
        "Colour",
        list(COLORS.keys()),
        index=0
    )

    selected_size = st.slider(
        "Brush size",
        min_value=5,
        max_value=45,
        value=20
    )

    selected_eraser_size = st.slider(
        "Eraser size",
        min_value=5,
        max_value=80,
        value=35
    )

    st.caption("Gesture controls")

    st.markdown(
        "- **Pinch** thumb and index finger: paint\n"
        "- **Open palm**: switch to next brush\n"
        "- **Closed fist**: erase"
    )

st.subheader("Live Webcam and Painting Canvas")


ctx = webrtc_streamer(
    key="virtual-spray-painter",
    video_processor_factory=PainterProcessor,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=False,
    rtc_configuration={
        "iceServers": [
            {
                "urls": [
                    "stun:stun.relay.metered.ca:80"
                ]
            },
            {
                "urls": [
                    "turn:global.relay.metered.ca:80",
                    "turn:global.relay.metered.ca:80?transport=tcp",
                    "turn:global.relay.metered.ca:443",
                    "turns:global.relay.metered.ca:443?transport=tcp"
                ],
                "username": st.secrets["TURN_USERNAME"],
                "credential": st.secrets["TURN_PASSWORD"]
            }
        ]
    },
)


# ============================================================
# CANVAS CONTROLS AND DOWNLOAD
# ============================================================

if ctx.video_processor:

    processor = ctx.video_processor

    processor.set_controls(
        selected_brush,
        selected_color,
        selected_size,
        selected_eraser_size
    )

    if processor.last_error:
        st.error(processor.last_error)

    st.caption(
        "The webcam is displayed on the left "
        "and your live painting canvas is on the right."
    )

    col1, col2 = st.columns(2)
    with col1:

        if st.button(
            "🧹 Clear canvas",
            use_container_width=True
        ):

            processor.clear_canvas()

    with col2:

        png_data = processor.get_png_bytes()

        if png_data:

            filename = (
                "artwork_"
                + datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )
                + ".png"
            )

            st.download_button(
                "⬇️ Download artwork",
                data=png_data,
                file_name=filename,
                mime="image/png",
                use_container_width=True
            )

else:

    st.info(
        "Click START above to turn on your webcam. "
        "Your browser may ask you to allow camera access."
    )

# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    "Tip: Use the sidebar to choose a brush, colour and size. "
    "The webcam must remain enabled while painting."
)