# utils.py
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np
from PIL import Image
from io import BytesIO

def preprocess_image(file_bytes, target_size=(224,224)):
    """
    Convert uploaded image bytes to a model-ready array.
    Handles RGB and grayscale images.
    """
    img = Image.open(BytesIO(file_bytes)).convert("RGB")
    img = img.resize(target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Use preprocess_input if model was trained with MobileNetV2, else divide by 255.0
    img_array = preprocess_input(img_array)  # For custom CNN, replace with: img_array/255.0
    return img_array
