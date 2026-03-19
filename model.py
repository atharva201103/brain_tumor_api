# model.py
"""Brain tumor classification model service using TFLite runtime."""

import os
import numpy as np
import logging
from utils import preprocess_image

logger = logging.getLogger(__name__)

# --- Model Configuration ---
TFLITE_PATH = os.path.join(os.path.dirname(__file__), "brain_tumor_model.tflite")
H5_PATH = os.path.join(os.path.dirname(__file__), "brain_tumor_model.h5")

# Class labels — alphabetical order matching Keras ImageDataGenerator
CLASS_LABELS = ["glioma", "meningioma", "no_tumor", "pituitary"]

# --- TFLite Interpreter (loaded once at module import) ---
_interpreter = None


def _load_model():
    """Load TFLite model. Falls back to .h5 via TensorFlow if .tflite not found."""
    global _interpreter

    if os.path.exists(TFLITE_PATH):
        logger.info(f"Loading TFLite model from '{TFLITE_PATH}'")
        try:
            from ai_edge_litert.interpreter import Interpreter
            _interpreter = Interpreter(model_path=TFLITE_PATH)
            logger.info("Using ai-edge-litert runtime")
        except ImportError:
            try:
                import tflite_runtime.interpreter as tflite
                _interpreter = tflite.Interpreter(model_path=TFLITE_PATH)
                logger.info("Using tflite-runtime")
            except ImportError:
                import tensorflow as tf
                _interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
                logger.info("Using tensorflow runtime")
        _interpreter.allocate_tensors()
        logger.info("✅ TFLite model loaded successfully")
    elif os.path.exists(H5_PATH):
        logger.warning(
            f"TFLite model not found. Run 'python convert_to_tflite.py' first. "
            f"Falling back to .h5 (requires full TensorFlow)."
        )
        import tensorflow as tf
        _h5_model = tf.keras.models.load_model(H5_PATH)
        # Convert in-memory to tflite
        converter = tf.lite.TFLiteConverter.from_keras_model(_h5_model)
        tflite_model = converter.convert()
        _interpreter = tf.lite.Interpreter(model_content=tflite_model)
        _interpreter.allocate_tensors()
        logger.info("✅ Model loaded from .h5 (converted in-memory to TFLite)")
    else:
        raise FileNotFoundError(
            f"No model file found. Expected '{TFLITE_PATH}' or '{H5_PATH}'."
        )


# Load on module import (once, at startup)
_load_model()


def predict_image(file_bytes: bytes) -> tuple[str, float]:
    """
    Predict tumor type from uploaded image bytes.
    Returns (predicted_class, confidence_percentage).
    """
    img_array = preprocess_image(file_bytes)

    input_details = _interpreter.get_input_details()
    output_details = _interpreter.get_output_details()

    _interpreter.set_tensor(input_details[0]["index"], img_array)
    _interpreter.invoke()
    prediction = _interpreter.get_tensor(output_details[0]["index"])

    predicted_idx = int(np.argmax(prediction))
    predicted_class = CLASS_LABELS[predicted_idx]
    confidence = float(np.max(prediction) * 100)

    logger.info(f"Prediction: {predicted_class} ({confidence:.1f}%)")
    return predicted_class, confidence
