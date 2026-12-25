# AI Virtual Spray Painter

**An AI-powered virtual painting application that allows users to draw on a digital canvas using hand gestures detected through a webcam.**

<!-- Add demo links when available -->
**Live Demo:** Coming soon  
**Demo Video:** Coming soon

## Project Overview

AI Virtual Spray Painter is a computer vision-based application that enables users to paint digitally without using a physical mouse, keyboard, or touchscreen for drawing. It uses a webcam to detect hand movements and gestures, allowing users to interact with a virtual canvas.

The application supports multiple brush styles, different colours, gesture-based painting, erasing, and keyboard shortcuts.

## Team Members

| Name | Role |
|---|---|
| [Member 1] | [Role / Responsibilities] |
| [Member 2] | [Role / Responsibilities] |
| [Member 3] | [Role / Responsibilities] |
| [Member 4] | [Role / Responsibilities] |

## Features

- Real-time hand tracking using MediaPipe.
- Gesture-based painting using pinch detection.
- Three brush styles: Spray, Ink, and Diffuse.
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
- Windows, macOS, or Linux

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

## Results

| Evaluation | Result |
|---|---|
| Hand landmark detection | [Add measured result] |
| Gesture recognition | [Add measured result] |
| Brush functionality | [Add tested result] |
| Eraser functionality | [Add tested result] |
| Drawing performance | [Add measured result] |

*Results will be updated with observations and measurements from project testing.*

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

## References

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [OpenCV Documentation](https://docs.opencv.org/)
- [NumPy Documentation](https://numpy.org/doc/)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
