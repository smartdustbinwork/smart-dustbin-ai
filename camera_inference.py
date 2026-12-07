import os
import time
import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from picamera2 import Picamera2


# ================================================================
# LITERT / TFLITE INTERPRETER
# ================================================================

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter


# ================================================================
# WASTE CLASSIFIER
# ================================================================

class WasteClassifier:
    """
    Raspberry Pi 4 + Camera Module 3 + EfficientNetV2-S

    Camera:
        Raspberry Pi Camera Module 3
        Picamera2 / libcamera

    Model:
        efficientnetv2s_stage2_best_fp16.tflite

    IMPORTANT:
        This inference pipeline intentionally matches
        the working laptop webcam_test.py:

            BGR webcam
                ↓
            BGR -> RGB
                ↓
            resize 224x224
                ↓
            float32
                ↓
            NO /255
                ↓
            model
                ↓
            argmax
                ↓
            raw output confidence

    Classes / model output order:

        0 = metal
        1 = paper and cardboard
        2 = plastic
        3 = reject and others
        4 = wet biodegradable
    """

    # ============================================================
    # MODEL CLASS ORDER
    # ============================================================

    DEFAULT_CLASSES = [
        "metal",
        "paper and cardboard",
        "plastic",
        "reject and others",
        "wet biodegradable",
    ]

    # ============================================================
    # INITIALIZATION
    # ============================================================

    def __init__(
        self,
        model_path,
        labels_path,
        camera_index=0,
        inference_interval=0.75,
        confidence_threshold=0.50,
        camera_width=640,
        camera_height=480,
        jpeg_quality=75,
    ):

        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)

        # Kept for compatibility with app.py.
        # Camera Module 3 does not use a V4L2 camera index.
        self.camera_index = camera_index

        # --------------------------------------------------------
        # Raspberry Pi performance settings
        # --------------------------------------------------------

        self.inference_interval = float(
            os.environ.get(
                "INFERENCE_INTERVAL",
                inference_interval
            )
        )

        self.confidence_threshold = float(
            os.environ.get(
                "CONFIDENCE_THRESHOLD",
                confidence_threshold
            )
        )

        self.camera_width = int(
            os.environ.get(
                "CAMERA_WIDTH",
                camera_width
            )
        )

        self.camera_height = int(
            os.environ.get(
                "CAMERA_HEIGHT",
                camera_height
            )
        )

        self.jpeg_quality = int(
            os.environ.get(
                "JPEG_QUALITY",
                jpeg_quality
            )
        )

        # ========================================================
        # LOAD LABELS
        # ========================================================

        self.labels = self._load_labels()

        self._validate_labels()

        # ========================================================
        # LOAD MODEL
        # ========================================================

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        print()
        print("=" * 70)
        print("SMART DUSTBIN - RASPBERRY PI")
        print("EfficientNetV2-S + Camera Module 3")
        print("=" * 70)

        print()
        print("Loading TFLite/LiteRT model...")
        print(f"Model: {self.model_path}")

        self.interpreter = Interpreter(
            model_path=str(self.model_path),
            num_threads=2
        )

        self.interpreter.allocate_tensors()

        self.input_details = (
            self.interpreter.get_input_details()
        )

        self.output_details = (
            self.interpreter.get_output_details()
        )

        if len(self.input_details) != 1:
            raise RuntimeError(
                f"Expected 1 model input, "
                f"found {len(self.input_details)}."
            )

        if len(self.output_details) < 1:
            raise RuntimeError(
                "Model has no output tensors."
            )

        self.input_info = self.input_details[0]
        self.output_info = self.output_details[0]

        self.input_shape = tuple(
            self.input_info["shape"].tolist()
        )

        self.input_dtype = self.input_info["dtype"]
        self.output_dtype = self.output_info["dtype"]

        # ========================================================
        # VERIFY MODEL INPUT
        # ========================================================

        if len(self.input_shape) != 4:
            raise RuntimeError(
                f"Expected NHWC image input, "
                f"got {self.input_shape}"
            )

        self.input_height = int(
            self.input_shape[1]
        )

        self.input_width = int(
            self.input_shape[2]
        )

        self.input_channels = int(
            self.input_shape[3]
        )

        if self.input_channels != 3:
            raise RuntimeError(
                f"Expected 3-channel RGB input, "
                f"got {self.input_channels} channels."
            )

        # This model was verified earlier as:
        #
        # [1, 224, 224, 3]
        # float32
        #
        # Keep a safety check so we don't accidentally
        # run a different model with incompatible preprocessing.

        if (
            self.input_height != 224
            or self.input_width != 224
        ):
            raise RuntimeError(
                "This Raspberry Pi inference code expects "
                f"a 224x224 model input, but found "
                f"{self.input_shape}."
            )

        if self.input_dtype != np.float32:
            raise RuntimeError(
                f"This model is expected to use float32 "
                f"input, but found {self.input_dtype}."
            )

        # ========================================================
        # VERIFY OUTPUT
        # ========================================================

        output_shape = tuple(
            self.output_info["shape"].tolist()
        )

        if np.prod(output_shape) != 5:
            raise RuntimeError(
                f"Expected 5 model outputs, "
                f"but found output shape {output_shape}."
            )

        if self.output_dtype != np.float32:
            raise RuntimeError(
                f"This model is expected to use float32 "
                f"output, but found {self.output_dtype}."
            )

        # ========================================================
        # THREADING / STATE
        # ========================================================

        self.lock = threading.Lock()

        self.camera = None

        self.running = False

        self.worker = None

        self.latest_frame = None

        self.latest_jpeg = None

        self.latest_prediction = {
            "label": "Waiting...",
            "raw_label": "",
            "confidence": 0.0,
            "accepted": False,
            "timestamp": None,
            "index": -1,
            "inference_ms": 0.0,
        }

        # ========================================================
        # STATISTICS
        # ========================================================

        self.counts = Counter(
            {
                label: 0
                for label in self.labels
            }
        )

        self.total_detections = 0

        self.last_inference_time = 0.0

        self.last_inference_ms = 0.0

        self.camera_fps = 0.0

        self._fps_counter = 0

        self._fps_start = time.monotonic()

        # ========================================================
        # START CAMERA
        # ========================================================

        self._open_camera()

        self.running = True

        # ========================================================
        # START CAMERA / INFERENCE THREAD
        # ========================================================

        self.worker = threading.Thread(
            target=self._capture_loop,
            name="camera-loop",
            daemon=True
        )

        self.worker.start()

        # ========================================================
        # STARTUP INFORMATION
        # ========================================================

        print()
        print("Model loaded successfully.")
        print(f"Input shape  : {self.input_shape}")
        print(f"Input dtype  : {self.input_dtype}")
        print(f"Output shape : {output_shape}")
        print(f"Output dtype : {self.output_dtype}")
        print()
        print("Preprocessing:")
        print("  Color       : RGB")
        print("  Resize      : 224 x 224")
        print("  Data type   : float32")
        print("  Pixel range : 0 - 255")
        print("  Normalize   : NO")
        print()
        print("Class order:")
        for i, label in enumerate(self.labels):
            print(f"  {i}: {label}")
        print()
        print(
            f"Confidence threshold: "
            f"{self.confidence_threshold:.2f}"
        )
        print(
            f"Inference interval: "
            f"{self.inference_interval:.2f} sec"
        )
        print()
        print(
            f"Camera resolution: "
            f"{self.camera_width}x{self.camera_height}"
        )
        print()
        print(
            "Raspberry Pi Camera Module 3 "
            "started successfully."
        )
        print("=" * 70)
        print()

    # =============================================================
    # LABELS
    # =============================================================

    def _load_labels(self):

        if not self.labels_path.exists():
            print(
                "WARNING: labels.txt not found."
            )

            print(
                "Using built-in model class order."
            )

            return list(self.DEFAULT_CLASSES)

        with open(
            self.labels_path,
            "r",
            encoding="utf-8"
        ) as f:

            labels = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if not labels:
            raise RuntimeError(
                "labels.txt is empty."
            )

        return labels

    # =============================================================
    # VALIDATE LABELS
    # =============================================================

    def _validate_labels(self):

        if len(self.labels) != 5:

            raise RuntimeError(
                "Expected exactly 5 labels, "
                f"found {len(self.labels)}."
            )

        expected = [
            "metal",
            "paper and cardboard",
            "plastic",
            "reject and others",
            "wet biodegradable",
        ]

        # Check exact model order.
        if self.labels != expected:

            raise RuntimeError(
                "\nIncorrect labels.txt order!\n\n"
                "The EfficientNetV2-S model expects:\n"
                "0 = metal\n"
                "1 = paper and cardboard\n"
                "2 = plastic\n"
                "3 = reject and others\n"
                "4 = wet biodegradable\n\n"
                f"But labels.txt contains:\n"
                f"{self.labels}\n\n"
                "Fix labels.txt before starting the app."
            )

    # =============================================================
    # CAMERA MODULE 3 / PICAMERA2
    # =============================================================

    def _open_camera(self):

        try:

            self.camera = Picamera2()

            camera_config = (
                self.camera.create_video_configuration(
                    main={
                        "size": (
                            self.camera_width,
                            self.camera_height,
                        ),
                        "format": "RGB888",
                    },
                    buffer_count=2,
                )
            )

            self.camera.configure(
                camera_config
            )

            self.camera.start()

            # Allow camera sensor to initialize.
            time.sleep(1.5)

        except Exception as exc:

            self.camera = None

            raise RuntimeError(
                "Could not start Raspberry Pi "
                f"Camera Module 3 using Picamera2: "
                f"{exc}"
            ) from exc

    # =============================================================
    # MODEL INPUT
    # =============================================================

    def _prepare_input(self, frame_rgb):
        """
        Prepare Camera Module 3 frame EXACTLY
        like the working laptop webcam_test.py.

        Laptop pipeline:

            BGR webcam
              ↓
            BGR -> RGB
              ↓
            resize 224x224
              ↓
            float32
              ↓
            NO /255
              ↓
            model

        Picamera2 already gives us RGB888,
        so we do NOT perform another color conversion.
        """

        # ---------------------------------------------------------
        # Resize exactly to model input
        # ---------------------------------------------------------

        image = cv2.resize(
            frame_rgb,
            (
                self.input_width,
                self.input_height,
            ),
            interpolation=cv2.INTER_AREA,
        )

        # ---------------------------------------------------------
        # Convert to float32
        # ---------------------------------------------------------

        image = image.astype(
            np.float32
        )

        # ---------------------------------------------------------
        # IMPORTANT:
        #
        # DO NOT normalize.
        #
        # The working webcam_test.py sends
        # RGB float32 values directly in the
        # 0..255 range.
        # ---------------------------------------------------------

        image = np.expand_dims(
            image,
            axis=0
        )

        return image

    # =============================================================
    # MODEL OUTPUT
    # =============================================================

    def _get_prediction(self, raw_output):
        """
        Process model output EXACTLY like webcam_test.py.

        webcam_test.py does:

            class_id = argmax(predictions)
            confidence = predictions[class_id]

        There is intentionally NO softmax here.
        """

        predictions = np.asarray(
            raw_output
        ).reshape(-1).astype(
            np.float32
        )

        # ---------------------------------------------------------
        # Safety check
        # ---------------------------------------------------------

        if len(predictions) != len(
            self.labels
        ):

            raise RuntimeError(
                f"Model output has "
                f"{len(predictions)} values "
                f"but labels.txt has "
                f"{len(self.labels)} labels."
            )

        # ---------------------------------------------------------
        # EXACT SAME LOGIC AS webcam_test.py
        # ---------------------------------------------------------

        class_id = int(
            np.argmax(predictions)
        )

        confidence = float(
            predictions[class_id]
        )

        label = self.labels[class_id]

        accepted = (
            confidence
            >= self.confidence_threshold
        )

        return {
            "label": (
                label
                if accepted
                else "Uncertain"
            ),

            "raw_label": label,

            "confidence": (
                confidence * 100.0
            ),

            "accepted": accepted,

            "timestamp": time.time(),

            "index": class_id,
        }

    # =============================================================
    # RUN INFERENCE
    # =============================================================

    def _run_inference(self, frame_rgb):

        # ---------------------------------------------------------
        # Prepare input
        # ---------------------------------------------------------

        input_tensor = (
            self._prepare_input(
                frame_rgb
            )
        )

        # ---------------------------------------------------------
        # Start timing
        # ---------------------------------------------------------

        start = time.perf_counter()

        # ---------------------------------------------------------
        # Send input to model
        # ---------------------------------------------------------

        self.interpreter.set_tensor(
            self.input_info["index"],
            input_tensor
        )

        # ---------------------------------------------------------
        # Run EfficientNetV2-S
        # ---------------------------------------------------------

        self.interpreter.invoke()

        # ---------------------------------------------------------
        # Get output
        # ---------------------------------------------------------

        raw_output = (
            self.interpreter.get_tensor(
                self.output_info["index"]
            )
        )

        # ---------------------------------------------------------
        # Calculate inference time
        # ---------------------------------------------------------

        elapsed = (
            time.perf_counter()
            - start
        ) * 1000.0

        # ---------------------------------------------------------
        # Process prediction
        # ---------------------------------------------------------

        prediction = (
            self._get_prediction(
                raw_output
            )
        )

        prediction[
            "inference_ms"
        ] = elapsed

        # ---------------------------------------------------------
        # Save inference information
        # ---------------------------------------------------------

        self.last_inference_time = (
            time.monotonic()
        )

        self.last_inference_ms = elapsed

        # ---------------------------------------------------------
        # Count accepted prediction
        # ---------------------------------------------------------

        if prediction["accepted"]:

            label = prediction[
                "raw_label"
            ]

            with self.lock:

                self.counts[
                    label
                ] += 1

                self.total_detections += 1

        # ---------------------------------------------------------
        # Save latest prediction
        # ---------------------------------------------------------

        with self.lock:

            self.latest_prediction = (
                prediction
            )

    # =============================================================
    # DRAW OVERLAY
    # =============================================================

    def _draw_overlay(
        self,
        frame_bgr
    ):

        with self.lock:

            prediction = dict(
                self.latest_prediction
            )

        label = prediction[
            "label"
        ]

        confidence = float(
            prediction.get(
                "confidence",
                0.0
            )
        )

        # ---------------------------------------------------------
        # Main prediction text
        # ---------------------------------------------------------

        if label == "Waiting...":

            result_text = (
                "Waiting for detection..."
            )

        elif label == "Uncertain":

            result_text = (
                f"Uncertain "
                f"({confidence:.1f}%)"
            )

        else:

            result_text = (
                f"{label} | "
                f"{confidence:.1f}%"
            )

        # ---------------------------------------------------------
        # Top information bar
        # ---------------------------------------------------------

        cv2.rectangle(
            frame_bgr,
            (0, 0),
            (
                frame_bgr.shape[1],
                58,
            ),
            (20, 20, 20),
            -1,
        )

        cv2.putText(
            frame_bgr,
            result_text,
            (12, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # ---------------------------------------------------------
        # Inference time
        # ---------------------------------------------------------

        inference_text = (
            f"Inference: "
            f"{self.last_inference_ms:.0f} ms"
        )

        cv2.putText(
            frame_bgr,
            inference_text,
            (
                12,
                frame_bgr.shape[0] - 12,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        return frame_bgr

    # =============================================================
    # CAMERA + INFERENCE LOOP
    # =============================================================

    def _capture_loop(self):

        while self.running:

            # ====================================================
            # CAPTURE FRAME
            # ====================================================

            try:

                # Picamera2 returns RGB888.
                frame_rgb = (
                    self.camera.capture_array(
                        "main"
                    )
                )

            except Exception as exc:

                print(
                    f"Camera capture error: "
                    f"{exc}"
                )

                time.sleep(0.2)

                continue

            if frame_rgb is None:

                time.sleep(0.05)

                continue

            # ====================================================
            # SAVE LATEST FRAME
            # ====================================================

            with self.lock:

                self.latest_frame = (
                    frame_rgb
                )

            # ====================================================
            # CAMERA FPS
            # ====================================================

            self._fps_counter += 1

            now = time.monotonic()

            if (
                now
                - self._fps_start
                >= 2.0
            ):

                self.camera_fps = (
                    self._fps_counter
                    /
                    (
                        now
                        - self._fps_start
                    )
                )

                self._fps_counter = 0

                self._fps_start = now

            # ====================================================
            # RATE-LIMIT INFERENCE
            # ====================================================

            should_infer = (
                (
                    now
                    - self.last_inference_time
                )
                >= self.inference_interval
                or
                self.latest_prediction[
                    "label"
                ]
                == "Waiting..."
            )

            if should_infer:

                try:

                    self._run_inference(
                        frame_rgb
                    )

                except Exception as exc:

                    print(
                        f"Inference error: "
                        f"{exc}"
                    )

                    with self.lock:

                        self.latest_prediction = {
                            "label":
                                "Inference error",

                            "raw_label":
                                "",

                            "confidence":
                                0.0,

                            "accepted":
                                False,

                            "timestamp":
                                time.time(),

                            "index":
                                -1,

                            "error":
                                str(exc),

                            "inference_ms":
                                0.0,
                        }

            # ====================================================
            # CONVERT RGB -> BGR FOR OPENCV
            # ====================================================

            frame_bgr = cv2.cvtColor(
                frame_rgb,
                cv2.COLOR_RGB2BGR
            )

            # ====================================================
            # DRAW DASHBOARD OVERLAY
            # ====================================================

            display = (
                self._draw_overlay(
                    frame_bgr
                )
            )

            # ====================================================
            # JPEG ENCODE
            # ====================================================

            ok, encoded = (
                cv2.imencode(
                    ".jpg",
                    display,
                    [
                        int(
                            cv2.IMWRITE_JPEG_QUALITY
                        ),
                        self.jpeg_quality,
                    ],
                )
            )

            if ok:

                with self.lock:

                    self.latest_jpeg = (
                        encoded.tobytes()
                    )

            # ====================================================
            # SMALL CPU-FRIENDLY DELAY
            # ====================================================

            time.sleep(0.005)

    # =============================================================
    # MJPEG STREAM
    # =============================================================

    def mjpeg_stream(self):

        while self.running:

            with self.lock:

                jpg = self.latest_jpeg

            if jpg is None:

                time.sleep(0.05)

                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: "
                + str(len(jpg)).encode()
                + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )

            time.sleep(0.03)

    # =============================================================
    # STATISTICS
    # =============================================================

    def get_stats(self):

        with self.lock:

            counts = {
                label: int(
                    self.counts[label]
                )
                for label in self.labels
            }

            total = int(
                self.total_detections
            )

            prediction = dict(
                self.latest_prediction
            )

        # ---------------------------------------------------------
        # Calculate percentages
        # ---------------------------------------------------------

        percentages = {}

        for label, count in (
            counts.items()
        ):

            if total:

                percentages[label] = round(
                    (
                        count
                        / total
                    ) * 100.0,
                    1,
                )

            else:

                percentages[label] = 0.0

        return {
            "labels":
                self.labels,

            "counts":
                counts,

            "percentages":
                percentages,

            "total_detections":
                total,

            "current":
                prediction,

            "camera_fps":
                round(
                    self.camera_fps,
                    1,
                ),

            "inference_ms":
                round(
                    self.last_inference_ms,
                    1,
                ),

            "inference_interval_seconds":
                self.inference_interval,

            "confidence_threshold":
                self.confidence_threshold,
        }

    # =============================================================
    # STATUS
    # =============================================================

    def get_status(self):

        return {
            "running":
                self.running,

            "model":
                str(self.model_path),

            "labels":
                str(self.labels_path),

            "input_shape":
                list(self.input_shape),

            "input_dtype":
                str(self.input_dtype),

            "output_dtype":
                str(self.output_dtype),

            "preprocessing":
                {
                    "color":
                        "RGB",

                    "size":
                        "224x224",

                    "dtype":
                        "float32",

                    "pixel_range":
                        "0-255",

                    "normalization":
                        False,
                },

            "camera":
                "Raspberry Pi Camera Module 3",

            "camera_backend":
                "Picamera2",

            "camera_resolution":
                [
                    self.camera_width,
                    self.camera_height,
                ],

            "inference_interval_seconds":
                self.inference_interval,

            "confidence_threshold":
                self.confidence_threshold,
        }

    # =============================================================
    # RESET STATISTICS
    # =============================================================

    def reset_stats(self):

        with self.lock:

            self.counts = Counter(
                {
                    label: 0
                    for label in self.labels
                }
            )

            self.total_detections = 0

    # =============================================================
    # CLOSE
    # =============================================================

    def close(self):

        self.running = False

        if (
            self.worker
            and self.worker.is_alive()
        ):

            self.worker.join(
                timeout=2.0
            )

        if self.camera is not None:

            try:

                self.camera.stop()

            except Exception:
                pass

            try:

                self.camera.close()

            except Exception:
                pass

            self.camera = None


# ================================================================
# GLOBAL CLASSIFIER INSTANCE
# ================================================================

_classifier_instance = None
