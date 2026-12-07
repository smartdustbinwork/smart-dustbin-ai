# Smart Dustbin AI

### Edge-AI Waste Classification • Raspberry Pi 4 • EfficientNet Lite Models

A camera-assisted smart waste-bin prototype combining an iris-style opening concept with edge inference and a monitoring dashboard.

This repository contains the computer-vision inference and Flask dashboard. Physical actuation and automatic waste routing are not yet implemented in this codebase.

---

## Project Overview

The project explores a smart bin that can recognize waste categories at the point of disposal. The prototype uses a circular, iris-inspired mechanical aperture, while the software uses a camera stream and TensorFlow Lite/LiteRT-compatible EfficientNet models to classify the observed item and display live system information.

| Area | Details |
|---|---|
| Edge Platform | Raspberry Pi 4 |
| Camera | Raspberry Pi Camera Module 3 |
| AI Runtime | LiteRT / TensorFlow Lite |
| Models | EfficientNet-B0 and EfficientNetV2-S FP16 |
| Web Interface | Flask dashboard |
| Classification | Five waste categories |
| Mechanical Concept | Iris-style circular opening |

## Prototype — Iris-Style Opening

The physical prototype explores a circular iris-inspired aperture for waste disposal.

### Mechanical Concept

- Circular top assembly forms the interface with the bin body.
- Iris-inspired aperture provides a centrally located opening.
- Layered ring structure demonstrates the mechanical concept.
- Future integration could connect classification results to controlled opening and closing.

> The prototype photograph documents the concept only. Exact dimensions, actuator geometry, CAD/STL files, and verified automated actuation were not included in the source package.

## Software Architecture

```mermaid
flowchart TD
    A[Camera Module 3] --> B[Frame Acquisition]
    B --> C[Image Preprocessing]
    C --> D[LiteRT Interpreter]
    D --> E[EfficientNet Model]
    E --> F[Class Prediction]
    F --> G[Confidence Threshold]
    G --> H[Statistics and Status]
    B --> I[MJPEG Video Stream]
    H --> J[Flask Dashboard]
    I --> J
    J --> K[Browser Interface]
```

## Inference Pipeline

1. Acquire frames using Picamera2.
2. Convert frames from BGR to RGB.
3. Resize images to the model's expected input dimensions.
4. Prepare the input tensor according to the model's preprocessing requirements.
5. Run inference using the LiteRT/TFLite interpreter.
6. Select the highest-scoring output class.
7. Evaluate the prediction against the configured confidence threshold.
8. Display predictions, confidence, FPS, inference timing, and statistics on the dashboard.

## Waste Classification Categories

The model uses five categories:

1. Metal
2. Paper and Cardboard
3. Plastic
4. Reject and Others
5. Wet Biodegradable

Predictions depend on training data, lighting, camera placement, and item presentation. Classification does not guarantee material identity or contamination status.

## Dashboard Features

- Live camera stream using MJPEG.
- Current predicted waste category.
- Confidence indicator.
- Accepted detection statistics.
- Per-class count and percentage.
- Camera FPS and inference timing.
- Model information and confidence threshold.
- Reset statistics functionality.
- LAN-accessible Flask dashboard.

## Repository Structure

```text
smart-dustbin-ai/
├── app.py
├── camera_inference.py
├── webcam_test.py
├── labels.txt
├── requirements.txt
├── efficientnetb0_stage2_best_fp16.tflite
├── efficientnetv2s_stage2_best_fp16.tflite
├── templates/
│   └── index.html
├── static/
│   └── style.css
└── images/
    └── iris-prototype.jpg
```

## Hardware Requirements

- Raspberry Pi 4
- Raspberry Pi Camera Module 3
- Raspberry Pi OS with camera support
- Compatible Python environment
- LiteRT/TFLite runtime
- Adequate power supply and cooling

**Platform Note:** The inference module uses Picamera2 and is intended for Raspberry Pi camera environments. A generic Windows computer or USB webcam may not run the main application without modifications.

## Installation

Clone the repository:

```bash
git clone https://github.com/smartdustbinwork/smart-dustbin-ai.git
cd smart-dustbin-ai
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Picamera2 is generally installed through Raspberry Pi OS packages and camera-stack support rather than a generic pip installation.

## Run the Dashboard

By default, the application selects the EfficientNetV2-S FP16 model.

```bash
python app.py
```

Open the dashboard:

```text
http://localhost:5000
```

To access it from another device on the same network:

```text
http://<RASPBERRY_PI_IP>:5000
```

The development server binds to `0.0.0.0:5000` for LAN access. Avoid exposing it publicly without authentication, TLS, and deployment hardening.

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| MODEL_PATH | efficientnetv2s_stage2_best_fp16.tflite | Model file |
| LABELS_PATH | labels.txt | Class labels |
| CAMERA_INDEX | 0 | Camera compatibility setting |
| INFERENCE_INTERVAL | 0.75 | Seconds between inference cycles |
| CONFIDENCE_THRESHOLD | 0.50 | Minimum accepted confidence |
| CAMERA_WIDTH | 640 | Capture width |
| CAMERA_HEIGHT | 480 | Capture height |
| JPEG_QUALITY | 75 | MJPEG image quality |

To use EfficientNet-B0 on Windows PowerShell:

```powershell
$env:MODEL_PATH = "efficientnetb0_stage2_best_fp16.tflite"
python app.py
```

## HTTP Endpoints

| Route | Method | Description |
|---|---|---|
| `/` | GET | Dashboard |
| `/video_feed` | GET | MJPEG camera stream |
| `/api/stats` | GET | Detection statistics |
| `/api/status` | GET | Model and runtime status |
| `/api/reset` | POST | Reset accumulated statistics |

## AI Models

| Model | Description |
|---|---|
| EfficientNet-B0 FP16 | Lightweight image classification model |
| EfficientNetV2-S FP16 | Default classification model |

Model artifacts are included as supplied. Accuracy, latency, power consumption, and comparative performance should be validated using a held-out dataset and on-device testing.

## Current Implementation vs Future Scope

### Implemented

- Camera-oriented inference pipeline.
- Model loading and classification.
- Waste category labels.
- Flask dashboard.
- MJPEG camera streaming.
- Statistics and status endpoints.
- Dashboard UI.

### Future Scope

- Automatic iris mechanism actuation.
- Servo or stepper motor integration.
- Automated waste compartment routing.
- Proximity and weight sensors.
- Jam detection and safety interlocks.
- Bio-enzyme dispensing integration.
- Cloud monitoring and telemetry.
- Authentication and production deployment.

## Troubleshooting

- **Camera initialization failure:** Verify camera detection and Picamera2 installation.
- **Model not found:** Run from the project root or configure `MODEL_PATH`.
- **Incorrect labels:** Ensure label order matches the model output.
- **Poor predictions:** Validate preprocessing, lighting, camera distance, and dataset quality.
- **Dashboard inaccessible:** Confirm LAN connectivity and firewall settings.
- **Runtime errors:** Check Python version, CPU architecture, and LiteRT compatibility.

## Development Notes

- Exclude virtual environments, credentials, datasets, and generated caches from Git.
- Preserve training preprocessing when exporting or replacing models.
- Validate confidence thresholds against representative data.
- Add manual override and hardware interlocks before controlling physical mechanisms.

## License

No license file was present in the supplied project archive. Add a suitable license and verify ownership or redistribution permissions for model weights and image assets before publishing.

---

**Smart Dustbin AI — Classify at the Edge, Design for Responsible Disposal.**
