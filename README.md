# Smart Dustbin — AI Waste Classification

Flask dashboard for live camera-based waste classification using TensorFlow Lite / LiteRT models.

## Included
- `app.py` — Flask dashboard and API routes
- `camera_inference.py` — camera and inference pipeline
- `webcam_test.py` — webcam test utility
- `templates/index.html`, `static/style.css` — dashboard UI
- `labels.txt` — waste category labels
- `efficientnetb0_stage2_best_fp16.tflite` — EfficientNet-B0 FP16 model
- `efficientnetv2s_stage2_best_fp16.tflite` — EfficientNetV2-S FP16 model

## Setup
Use Python 3.10+ (confirm compatibility with the LiteRT package for your target device).

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Run dashboard
```bash
python app.py
```
Open `http://localhost:5000`. To access from another device on the same LAN, use the host machine's IP address and port 5000.

## Configuration
Environment variables:
- `MODEL_PATH` (default: `efficientnetv2s_stage2_best_fp16.tflite`)
- `LABELS_PATH` (default: `labels.txt`)
- `CAMERA_INDEX` (default: `0`)

## Notes
- Model files are included in this repository; choose the desired model with `MODEL_PATH`.
- Do not commit credentials, local virtual environments, caches, or private datasets.
