import os
from flask import Flask, render_template, Response, jsonify
from camera_inference import WasteClassifier

MODEL_PATH = os.environ.get("MODEL_PATH", "efficientnetv2s_stage2_best_fp16.tflite")
LABELS_PATH = os.environ.get("LABELS_PATH", "labels.txt")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))

app = Flask(__name__)

classifier = WasteClassifier(
    model_path=MODEL_PATH,
    labels_path=LABELS_PATH,
    camera_index=CAMERA_INDEX,
)

@app.route("/")
def index():
    return render_template("index.html", labels=classifier.labels)

@app.route("/video_feed")
def video_feed():
    return Response(
        classifier.mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

@app.route("/api/stats")
def stats():
    return jsonify(classifier.get_stats())

@app.route("/api/status")
def status():
    return jsonify(classifier.get_status())

@app.route("/api/reset", methods=["POST"])
def reset():
    classifier.reset_stats()
    return jsonify({"ok": True})

if __name__ == "__main__":
    # 0.0.0.0 lets another device on the same LAN open the dashboard.
    # threaded=False avoids creating unnecessary concurrent inference work.
    print("Starting Smart Dustbin dashboard...")
    print(f"Model: {MODEL_PATH}")
    print(f"Labels: {LABELS_PATH}")
    print(f"Open http://<RASPBERRY_PI_IP>:5000 from another device.")
    app.run(host="0.0.0.0", port=5000, threaded=False, debug=False)
