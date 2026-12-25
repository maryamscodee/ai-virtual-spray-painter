# AI Virtual Spray Painter

An AI-powered virtual painting application that allows users to draw on a digital canvas using hand gestures detected through a webcam.

## Project Overview

AI Virtual Spray Painter is a computer vision-based application that enables users to paint digitally without using a physical mouse, keyboard, or touchscreen for drawing. It uses a webcam to detect hand movements and gestures, allowing users to interact with a virtual canvas.

The application supports multiple brush styles, different colours, gesture-based painting, erasing, and keyboard shortcuts.

## Team Members

| Name | Responsibilities |
|---|---|
| Munira Qutubuddin | Hand detection, MediaPipe integration and gesture recognition |
| Maryam Saeed | Drawing engine, brush algorithms, cursor smoothing and painting logic |
| Anoosha Zubair | Canvas interaction, colour controls, keyboard shortcuts, testing and evaluation |

All team members contribute to integration, debugging and final project testing.

## Features

- Real-time hand tracking using MediaPipe.
- Gesture-based painting using pinch detection.
- Three brush styles: Spray, Ink and Diffuse.
- Multiple selectable colours.
- Fist gesture for erasing.
- Open-palm gesture for switching brushes.
- Cursor smoothing for more controlled drawing.
- Keyboard controls for canvas and brush management.
- Save the finished canvas as an image.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## Hand Tracking Model

The project uses the MediaPipe Hand Landmarker model (`hand_landmarker.task`) to detect hand landmarks from webcam frames.

The model file is included in this repository and is required to run the application.

## Installation and Setup

### Requirements

- Python 3.12
- A working webcam
- Windows, macOS or Linux

### 1. Clone the repository

```bash
git clone https://github.com/maryamscodee/ai-virtual-spray-painter.git
cd ai-virtual-spray-painter
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows:**

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
python main.py
```

Make sure `hand_landmarker.task` is in the same directory as `main.py`.

## Gesture Controls

| Gesture | Action |
|---|---|
| Pinch | Paint on the canvas |
| Open palm | Switch to the next brush |
| Fist | Erase |

## Keyboard Controls

| Key | Action |
|---|---|
| B | Switch brush |
| E | Activate eraser |
| P | Activate paint mode |
| 1–6 | Select colour |
| + / - | Increase or decrease brush size |
| C | Clear canvas |
| S | Save canvas as PNG |
| Q | Quit application |

## Dataset and Model Information

This project uses live webcam input rather than a separately collected image dataset.

Hand landmark detection is performed using the pretrained MediaPipe Hand Landmarker model. The application processes webcam frames and uses detected hand landmarks to recognize gestures and control drawing.

**Model:** `hand_landmarker.task`

**Model source:** [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)

## Results and Testing

The application has been tested for its core interactive features.

| Test | Observed Result |
|---|---|
| Hand detection | Hand landmarks detected through webcam input |
| Pinch-to-paint | Painting starts when pinch gesture is detected |
| Pinch release | Painting stops when the pinch is released |
| Brush switching | Open-palm gesture switches between brushes |
| Erasing | Fist gesture activates erasing |
| Brush selection | Three brush styles are available |
| Canvas controls | Keyboard controls support colour selection, clearing and saving |

Further testing will evaluate drawing accuracy, gesture recognition consistency and cursor stability.

## Project Structure

```text
ai-virtual-spray-painter/
│
├── main.py
├── hand_landmarker.task
├── requirements.txt
├── README.md
└── .gitignore
```
## Application Screenshot

![AI Virtual Spray Painter](Screenshot.png)

## References

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [OpenCV Documentation](https://docs.opencv.org/)
- [NumPy Documentation](https://numpy.org/doc/)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
