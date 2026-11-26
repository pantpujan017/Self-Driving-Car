<div align="center">

# 🚗 Camera-Based Self-Driving Car

### A Raspberry Pi 4 autonomous-driving prototype using lane-following, computer vision, and embedded motor control

[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%204-red?logo=raspberrypi)](https://www.raspberrypi.com/)
[![Language](https://img.shields.io/badge/Language-Python-blue?logo=python)](https://www.python.org/)
[![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-green?logo=opencv)](https://opencv.org/)
[![Inference](https://img.shields.io/badge/Inference-TensorFlow%20Lite-orange)](https://www.tensorflow.org/lite)
[![Object Detection](https://img.shields.io/badge/Object%20Detection-YOLOv4--Tiny-purple)](https://github.com/AlexeyAB/darknet)
[![Project](https://img.shields.io/badge/Project-Bachelor's%20Final%20Year%20Project-informational)](#)

**A small-scale, camera-based autonomous vehicle built as a Bachelor's final-year project.**

[Demo](#demo) · [Features](#features) · [Architecture](#system-architecture) · [Hardware](#hardware) · [Setup](#getting-started) · [Repository](#project-structure)

</div>

---

## Overview

This project explores a compact autonomous-driving prototype built around a **Raspberry Pi 4 Model B (4 GB)**. A Raspberry Pi camera provides the visual input. A TensorFlow Lite lane-following model estimates steering, while separate YOLOv4-Tiny programs detect vehicles or stop signs. Motor commands are sent through an **L298N motor driver** to the car's DC motors.

The project is designed for a small, controlled test track. It is an educational embedded-computer-vision prototype, not a road-certified or production autonomous-vehicle system.

## Demo

The short clip below shows the physical car on the indoor test track.

<p align="center">
  <img src="assets/demo/lane-following-test.gif" alt="Raspberry Pi self-driving car moving on a marked indoor test track" width="760" />
</p>

<p align="center">
  <a href="assets/demo/lane-following-test.mp4"><strong>▶ Open or download the MP4 demo</strong></a>
</p>

## Features

- **Camera-based lane following** — captures frames with `Picamera2`, preprocesses the image, and uses a TensorFlow Lite model to estimate steering.
- **Embedded motor control** — sends speed and steering commands through an L298N motor driver using Raspberry Pi GPIO.
- **Vehicle detection mode** — `object_detect.py` uses YOLOv4-Tiny with the COCO class list to detect cars, motorcycles, buses, and trucks; the program can pause the car when a vehicle is detected.
- **Stop-sign detection mode** — `stop.py` uses YOLOv4-Tiny to identify stop signs and trigger a short stop before lane following resumes.
- **Data collection and model training scripts** — includes modules for recording camera frames/steering data and training the lane-following model.
- **Manual keyboard helper** — includes a Pygame-based keyboard input module for manual-control experiments.
- **Camera-only perception setup** — the documented build does not rely on ultrasonic, GPS, or IMU modules for its driving logic.

> **Note:** Lane following, vehicle detection, and stop-sign detection are provided as separate run modes/scripts. Review the corresponding script before running the car; do not assume every mode is enabled by `RunMain.py`.

## Project Demonstrations

The following photos were supplied with the project and show detection overlays captured during demonstrations.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/images/stop-sign-detection.jpg" alt="Stop-sign detection overlay on the test track" width="100%" />
      <br/><strong>Stop-sign detection</strong>
      <br/><sub>Example frame showing a detected stop sign and the model's per-frame confidence label.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/images/traffic-light-green-detection.jpg" alt="Traffic-light green-state detection overlay" width="100%" />
      <br/><strong>Traffic-light demo — green</strong>
      <br/><sub>Example visual output from the supplied traffic-light demonstration capture.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/images/traffic-light-red-detection.jpg" alt="Traffic-light red-state detection overlay" width="100%" />
      <br/><strong>Traffic-light demo — red</strong>
      <br/><sub>Example visual output from the supplied traffic-light demonstration capture.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/images/car-on-test-track.jpg" alt="Prototype car on the marked indoor test track" width="100%" />
      <br/><strong>Physical prototype</strong>
      <br/><sub>Raspberry Pi-powered car on the indoor lane-marked test track.</sub>
    </td>
  </tr>
</table>

> **Media/source note:** The traffic-light screenshots are included as demonstration evidence supplied with the project. A corresponding traffic-light implementation file is not present in the repository's current top-level source listing, so traffic-light detection is not described as a reproducible feature of the checked-in code.
>
> Confidence percentages drawn over individual images are model confidence outputs for those frames. They are **not** equivalent to dataset-level accuracy or a validated performance benchmark.

## System Architecture

```mermaid
flowchart TD
    A[Pi Camera / Picamera2] --> B[Frame capture]
    B --> C[Preprocessing: crop, RGB-to-YUV, blur, resize, normalize]
    C --> D[TensorFlow Lite lane model<br/>model.tflite]
    D --> E[Steering estimate]
    E --> H[MotorModule.py]
    B --> F[YOLOv4-Tiny detection modes]
    F --> G[Vehicle or stop-sign decision]
    G --> H
    H --> I[L298N motor driver]
    I --> J[DC motors / vehicle movement]
    K[Data collection scripts] --> L[Training.py]
    L --> D
```

### Main processing flow

1. `WebcamModule.py` starts the Raspberry Pi camera using `Picamera2` and provides resized frames.
2. The lane-following scripts crop and preprocess the image (including RGB-to-YUV conversion, Gaussian blur, resizing, and normalization).
3. `model.tflite` runs inference and returns a steering value.
4. `MotorModule.py` converts speed and steering commands into GPIO output for the L298N motor driver.
5. In the object-detection modes, YOLOv4-Tiny processes frames periodically and can trigger a stop response for a detected vehicle or stop sign.

## Hardware

The repository and project configuration indicate the following build:

| Component | Role |
|---|---|
| Raspberry Pi 4 Model B (4 GB) | On-board processing and control |
| Raspberry Pi Camera Module | Visual input for lane following and object detection |
| L298N motor driver | Interfaces GPIO control with the DC motors |
| Four DC geared motors and wheeled chassis | Vehicle movement |
| Battery / motor power supply | Powers the prototype (match the supply to your hardware and driver) |
| Marked indoor test track | Controlled environment for demonstrations |

The project uses camera input for perception; no ultrasonic, GPS, or IMU module is documented as part of the driving setup.

## Software and Models

| Technology / file | Purpose |
|---|---|
| Python | Main application and control scripts |
| OpenCV | Image processing and OpenCV DNN inference |
| NumPy | Frame and model-input processing |
| Picamera2 | Raspberry Pi camera capture |
| TensorFlow Lite Runtime | Runs the lane-following model on the Raspberry Pi |
| YOLOv4-Tiny (`.cfg` + `.weights`) | Vehicle and stop-sign detection modes |
| `coco.names` | Class labels used by YOLO-based detection |
| `RPi.GPIO` | GPIO control for the motor driver |
| Pygame | Keyboard input helper |
| Pandas | Data collection/logging support |

## Project Structure

```text
Self-Driving-Car/
├── DataCollectionModule.py    # Camera/steering data collection helper
├── KeyboardModule.py          # Keyboard input helper
├── MotorModule.py             # L298N and GPIO motor control
├── RunMain.py                 # Main lane-following mode
├── Training.py                # Lane model training script
├── WebcamModule.py            # Picamera2 frame capture
├── data_collection.py         # Data collection entry point
├── merge.py                   # Data/log merging utility
├── model.tflite               # TensorFlow Lite lane-following model
├── object_detect.py           # Lane following + vehicle detection mode
├── stop.py                    # Lane following + stop-sign detection mode
├── coco.names                 # YOLO class names
├── yolov4-tiny.cfg             # YOLOv4-Tiny configuration
├── yolov4-tiny.weights         # YOLOv4-Tiny weights
├── tensorflow-lite_64.deb      # Supplied 64-bit TensorFlow Lite package
├── utlis.py                    # Utility functions
└── assets/                     # Project photos and demo media (add from this package)
    ├── demo/
    └── images/
```

## Getting Started

### 1. Hardware and operating-system requirements

- Raspberry Pi 4 Model B (4 GB) or a compatible Raspberry Pi setup.
- Raspberry Pi OS 64-bit, with the camera enabled and supported by Picamera2.
- Raspberry Pi Camera Module connected and tested.
- L298N motor driver, DC motors, chassis, and a suitable motor power supply.
- A controlled indoor test track with visible lane markings.

This project uses Raspberry Pi-specific libraries and GPIO, so it is **not a plug-and-play Windows/macOS application**. The following steps are intended for the Raspberry Pi.

### 2. Clone the repository

```bash
git clone https://github.com/pantpujan017/Self-Driving-Car.git
cd Self-Driving-Car
```

### 3. Install system packages

Install the Raspberry Pi camera, GPIO, and OpenCV packages using the package manager supported by your Raspberry Pi OS release. For Raspberry Pi OS releases that provide these packages through APT, the starting point is:

```bash
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-picamera2 python3-rpi.gpio
```

The repository also includes `tensorflow-lite_64.deb`. It is a 64-bit Debian package; install it only if it is compatible with your Raspberry Pi OS and architecture:

```bash
sudo apt install ./tensorflow-lite_64.deb
```

Check that the modules used by the project are available before connecting motor power. The exact package versions may need adjustment for your Raspberry Pi OS/Python release.

### 4. Check model and YOLO files

The following files are used by the inference scripts and should remain available in the repository working directory:

- `model.tflite`
- `yolov4-tiny.cfg`
- `yolov4-tiny.weights`
- `coco.names`

**Important path adjustment:** The current `RunMain.py`, `object_detect.py`, and `stop.py` source uses a developer-specific absolute path for `model.tflite` (`/home/pujan/Desktop/Self/model.tflite`). Before running on your Raspberry Pi, update the `model_path` value in each relevant script to the actual location of `model.tflite` on your device. This hard-coded path is a known portability limitation of the current code.

### 5. Run a mode

Run one motor-control program at a time. Start with the basic lane-following mode:

```bash
python3 RunMain.py
```

Other modes are separate scripts:

```bash
# Lane following with YOLO vehicle detection
python3 object_detect.py

# Lane following with YOLO stop-sign detection
python3 stop.py
```

Press `q` to exit the OpenCV window where supported, or stop the process with `Ctrl+C`. The scripts include cleanup logic for the camera/display and motor controller; always verify that the wheels are safely raised or the car is restrained during initial testing.

### 6. Collect data and train the lane model

The repository contains data-collection and training utilities:

```bash
python3 data_collection.py
python3 Training.py
```

Review the scripts and their expected folder/data format before running them. Keep a backup of the existing `model.tflite` before replacing it with a newly trained model.

## Safety and Limitations

- This is a small educational prototype demonstrated on a controlled indoor track. **Do not operate it on public roads or around people, pets, or vehicles.**
- Keep the wheels raised or disconnect motor power while testing software and GPIO wiring.
- Confirm the motor driver's voltage/current limits and use an appropriate, separate motor supply where required. Do not power motors directly from Raspberry Pi GPIO pins.
- Camera-based perception can fail under changes in lighting, shadows, camera angle, track markings, or occlusion.
- YOLO confidence scores shown on a frame are not an overall accuracy measurement.
- The current scripts contain device-specific assumptions, including a hard-coded model path. They may need adjustment for another Raspberry Pi or OS image.
- No formal benchmark report or reproducible accuracy/FPS evaluation is included in this repository. Performance values should be measured on the target hardware before being reported.

## Future Improvements

- Replace hard-coded model paths with configuration or paths relative to the repository.
- Add a single configuration file for camera settings, GPIO pins, throttle, and steering sensitivity.
- Add robust shutdown handling and a physical emergency-stop switch.
- Improve detection validation across lighting and track conditions.
- Add a repeatable test procedure with documented FPS, latency, and detection metrics.
- Consolidate lane following and detection modes behind a clear runtime mode selector.
- Add wiring diagrams, a bill of materials, and a reproducible Raspberry Pi setup guide.

## Author

**Pujan Pant** — developed as a Bachelor's final-year project.

- GitHub: [@pantpujan017](https://github.com/pantpujan017)
- Repository: [pantpujan017/Self-Driving-Car](https://github.com/pantpujan017/Self-Driving-Car)

## License

A `LICENSE` file was not present in the repository when this README was prepared. Until a license is added, reuse and redistribution permissions are not explicitly granted. Add a license file if you intend to make the project open source.

---

<div align="center">

**Built as an embedded AI and computer-vision prototype.**

</div>
