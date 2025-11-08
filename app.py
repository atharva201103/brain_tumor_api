# app.py
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from model import predict_image

app = FastAPI(title="Brain Tumor Classification API")

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Upload an MRI image and get the predicted tumor type with confidence.
    """
    try:
        file_bytes = await file.read()
        predicted_class, confidence = predict_image(file_bytes)
        return JSONResponse(content={
            "predicted_class": predicted_class,
            "confidence": confidence
        })
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)
