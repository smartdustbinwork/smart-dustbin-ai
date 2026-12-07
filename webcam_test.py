import cv2
import numpy as np
import tensorflow as tf
import time

# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = r".\models\tflite\efficientnetv2s_stage2_best_fp16.tflite"

LABELS = [
    "metal",
    "paper and cardboard",
    "plastic",
    "reject and others",
    "wet biodegradable"
]

IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.50

# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("SMART DUSTBIN - EFFICIENTNETV2-S CAMERA TEST")
print("=" * 70)

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Model loaded successfully.")
print("Model:", MODEL_PATH)
print("Input :", input_details[0]["shape"])
print("Input dtype :", input_details[0]["dtype"])
print("Output:", output_details[0]["shape"])
print("Output dtype :", output_details[0]["dtype"])

# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Cannot open laptop camera.")
    exit()

print()
print("Camera started.")
print("Press Q to quit.")
print()

# ============================================================
# CAMERA LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Cannot read camera frame.")
        break

    start_time = time.perf_counter()

    # --------------------------------------------------------
    # PREPROCESS
    # --------------------------------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = cv2.resize(
        rgb,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    # EfficientNetV2-S model expects float32 RGB values
    image = image.astype(np.float32)

    image = np.expand_dims(image, axis=0)

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    interpreter.set_tensor(
        input_details[0]["index"],
        image
    )

    interpreter.invoke()

    predictions = interpreter.get_tensor(
        output_details[0]["index"]
    )[0]

    inference_time = (
        time.perf_counter() - start_time
    ) * 1000

    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    class_id = int(np.argmax(predictions))

    confidence = float(
        predictions[class_id]
    )

    predicted_class = LABELS[class_id]

    # --------------------------------------------------------
    # DISPLAY MAIN RESULT
    # --------------------------------------------------------

    if confidence >= CONFIDENCE_THRESHOLD:
        result_text = (
            f"{predicted_class}: "
            f"{confidence * 100:.1f}%"
        )
    else:
        result_text = (
            f"LOW CONFIDENCE: "
            f"{predicted_class} "
            f"{confidence * 100:.1f}%"
        )

    # --------------------------------------------------------
    # FIXED WASTE PLACEMENT BOX
    # --------------------------------------------------------

    h, w = frame.shape[:2]

    box_width = int(w * 0.55)
    box_height = int(h * 0.65)

    x1 = (w - box_width) // 2
    y1 = (h - box_height) // 2
    x2 = x1 + box_width
    y2 = y1 + box_height

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        3
    )

    cv2.putText(
        frame,
        "PLACE ONE WASTE ITEM HERE",
        (x1, y1 - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # --------------------------------------------------------
    # MAIN PREDICTION
    # --------------------------------------------------------

    cv2.putText(
        frame,
        result_text,
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    # --------------------------------------------------------
    # INFERENCE TIME
    # --------------------------------------------------------

    cv2.putText(
        frame,
        f"Inference: {inference_time:.0f} ms",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    # --------------------------------------------------------
    # ALL PROBABILITIES
    # --------------------------------------------------------

    y = 110

    for i, label in enumerate(LABELS):

        prob = float(predictions[i]) * 100

        line = f"{label}: {prob:.1f}%"

        cv2.putText(
            frame,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        y += 25

    # --------------------------------------------------------
    # SHOW CAMERA
    # --------------------------------------------------------

    cv2.imshow(
        "Smart Dustbin - EfficientNetV2-S",
        frame
    )

    # Q = quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("Camera test finished.")