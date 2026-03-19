"""
Convert the Keras .h5 model to TensorFlow Lite format.
Run this once locally before deployment.
Usage: python convert_to_tflite.py
"""
import tensorflow as tf
import os

H5_PATH = "brain_tumor_model.h5"
TFLITE_PATH = "brain_tumor_model.tflite"

def convert():
    if not os.path.exists(H5_PATH):
        print(f"❌ Model file '{H5_PATH}' not found.")
        return

    print(f"📦 Loading model from '{H5_PATH}'...")
    model = tf.keras.models.load_model(H5_PATH)

    print("🔄 Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(TFLITE_PATH, "wb") as f:
        f.write(tflite_model)

    h5_size = os.path.getsize(H5_PATH) / (1024 * 1024)
    tflite_size = os.path.getsize(TFLITE_PATH) / (1024 * 1024)
    print(f"✅ Saved '{TFLITE_PATH}' ({tflite_size:.1f} MB, was {h5_size:.1f} MB)")

if __name__ == "__main__":
    convert()
