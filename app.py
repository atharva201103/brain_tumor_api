# app.py
"""Brain Tumor Classification API — FastAPI application."""

import logging
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from model import predict_image
from utils import validate_upload, InvalidImageError

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# --- App ---
app = FastAPI(
    title="Brain Tumor Classification API",
    description="Upload a brain MRI image to classify the tumor type.",
    version="1.0.0",
)

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Static files (frontend) ---
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# --- Routes ---

@app.get("/")
async def root():
    """Serve the frontend or return health status."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"status": "healthy", "message": "Brain Tumor Classification API is running."}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Upload a brain MRI image and get the predicted tumor type.

    - **file**: MRI image (JPEG, PNG, BMP, or TIFF)
    - **Returns**: predicted_class and confidence (0-100%)
    """
    logger.info(f"Received upload: {file.filename} ({file.content_type})")

    try:
        file_bytes = await file.read()

        # Validate
        validate_upload(file.content_type, file_bytes)

        # Predict
        predicted_class, confidence = predict_image(file_bytes)

        return JSONResponse(content={
            "success": True,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 2),
            "filename": file.filename,
        })

    except InvalidImageError as e:
        logger.warning(f"Validation error: {e}")
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred during prediction.")
