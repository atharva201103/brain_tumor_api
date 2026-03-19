# utils.py
"""Image preprocessing and validation utilities."""

import numpy as np
from PIL import Image
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

# --- Constants ---
ALLOWED_EXTENSIONS = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
TARGET_SIZE = (224, 224)


class InvalidImageError(Exception):
    """Raised when the uploaded file is not a valid image."""
    pass


def validate_upload(content_type: str, file_bytes: bytes) -> None:
    """Validate uploaded file type and size."""
    if content_type not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(
            f"Unsupported file type '{content_type}'. "
            f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise InvalidImageError(
            f"File too large ({len(file_bytes) / (1024*1024):.1f} MB). "
            f"Max allowed: {MAX_FILE_SIZE_MB} MB."
        )


def preprocess_image(file_bytes: bytes, target_size: tuple = TARGET_SIZE) -> np.ndarray:
    """
    Convert uploaded image bytes to a model-ready array.
    Uses /255.0 normalization to match training pipeline.
    """
    try:
        img = Image.open(BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        logger.error(f"Failed to open image: {e}")
        raise InvalidImageError("Could not read the uploaded file as an image.")

    img = img.resize(target_size)
    img_array = np.array(img, dtype=np.float32)
    img_array = img_array / 255.0  # Must match training rescale=1./255
    img_array = np.expand_dims(img_array, axis=0)
    return img_array
