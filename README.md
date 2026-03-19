# 🧠 Brain Tumor Classification — AI-Powered MRI Analysis

A production-ready deep learning web application that classifies brain MRI scans into four categories using a custom CNN model served via FastAPI.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![TFLite](https://img.shields.io/badge/TFLite-Runtime-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🔬 How It Works

1. **User uploads** a brain MRI image via the web UI or API
2. **Image is preprocessed** — resized to 224×224, normalized to [0, 1]
3. **CNN model predicts** the tumor type from four classes:
   - **Glioma** — tumor from glial cells
   - **Meningioma** — tumor from meninges
   - **Pituitary** — tumor in the pituitary gland
   - **No Tumor** — healthy scan
4. **Result is returned** with the classification and confidence score

## 🏗️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | FastAPI (Python) |
| **ML Runtime** | TensorFlow Lite |
| **Frontend** | HTML + CSS + JavaScript |
| **Model** | Custom CNN (3x Conv2D + MaxPool, Dense, Dropout) |
| **Deployment** | Render (free tier) |

## 📁 Project Structure

```
Brain_tumor_api-main/
├── app.py                    # FastAPI application (routes, CORS, static files)
├── model.py                  # TFLite model loading & prediction service
├── utils.py                  # Image preprocessing & input validation
├── convert_to_tflite.py      # Script to convert .h5 → .tflite
├── brain_tumor_model.h5      # Trained Keras model (source)
├── brain_tumor_model.tflite  # Optimized TFLite model (runtime)
├── requirements.txt          # Python dependencies
├── Procfile                  # Render process config
├── render.yaml               # Render Blueprint spec
├── .gitignore
├── README.md
└── static/
    ├── index.html            # Frontend UI
    ├── style.css             # Styles (dark theme)
    └── script.js             # Upload & result logic
```

## 🚀 Run Locally

### Prerequisites
- Python 3.10+ installed
- The trained model file (`brain_tumor_model.h5`) in the project root

### Setup

```bash
# Clone the repository
git clone https://github.com/<your-username>/Brain_tumor_api.git
cd Brain_tumor_api

# Create a virtual environment
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Convert model to TFLite (run once)
python convert_to_tflite.py

# Start the server
uvicorn app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

## 📡 API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{"status": "healthy"}
```

### Predict Tumor Type

```bash
curl -X POST http://localhost:8000/predict/ \
  -F "file=@path/to/mri_image.jpg"
```

Response:
```json
{
  "success": true,
  "predicted_class": "glioma",
  "confidence": 94.72,
  "filename": "mri_image.jpg"
}
```

### Interactive API Docs

Visit **http://localhost:8000/docs** for Swagger UI.

## ☁️ Deploy to Render

1. Push your code to GitHub (ensure `.tflite` model is committed)
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo
4. Render auto-detects `render.yaml` — click **Deploy**
5. Your app will be live at `https://brain-tumor-classifier.onrender.com`

> **Note**: Free tier may have cold starts (first request takes ~30s). The app will spin down after 15 minutes of inactivity.

## 💡 Future Improvements

- **Model upgrades**: Use transfer learning (MobileNetV2, EfficientNet) for higher accuracy
- **Grad-CAM visualization**: Show heatmaps highlighting areas the model focused on
- **Batch prediction**: Upload multiple images at once
- **User authentication**: Add login for medical professionals
- **Database**: Store prediction history with timestamps
- **Docker**: Add `Dockerfile` for containerized deployment
- **CI/CD**: GitHub Actions for automated testing and deployment

## 📄 License

MIT License — free for personal and educational use.
