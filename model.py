# model.py
import numpy as np
from tensorflow.keras.models import load_model
from utils import preprocess_image

# Load your trained model once
MODEL_PATH = "brain_tumor_model.h5"
model = load_model(MODEL_PATH)

# Class labels (must match training generator)
class_labels = ["glioma", "meningioma", "no_tumor", "pituitary"]

def predict_image(file_bytes):
    """
    Predict tumor type from uploaded image bytes.
    Returns predicted class and confidence.
    """
    img_array = preprocess_image(file_bytes)
    prediction = model.predict(img_array)
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = float(np.max(prediction) * 100)
    return predicted_class, confidence
