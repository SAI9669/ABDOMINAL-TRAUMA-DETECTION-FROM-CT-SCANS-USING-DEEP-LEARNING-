# RSNA Abdominal Trauma Detection

A deep learning system for detecting abdominal injuries (bowel and mesenteric injuries) from CT scans using EfficientNet-B4. Trained on the RSNA Abdominal Trauma Detection dataset.

## 🎯 Features

- **Injury Detection**: Classifies bowel injury and mesenteric injury from CT images
- **Multiple Input Formats**: Supports DICOM files and standard images (PNG/JPG)
- **Web Interface**: Interactive Gradio-based web application
- **REST API**: Flask-based API for integration with other applications
- **Pre-trained Model**: Includes trained EfficientNet-B4 model with ~70.5% AUC

## 📁 Project Structure

```
Abdomin/
├── model/
│   ├── best_model.pth          # Trained model weights
│   └── model_info.json         # Model configuration
├── dataset/
│   └── rsna_data/              # RSNA dataset files
├── test_images/                # Sample test images
├── app_integration.py          # Core prediction module
├── web_app.py                  # Gradio web interface
├── flask_api.py                # REST API server
├── quick_predict.py            # Quick prediction script
├── rsna_kaggle.ipynb          # Training notebook
├── rsna_kaggle_improved.ipynb # Improved training notebook
└── Trained_abdomen_rsna.ipynb # Model training documentation
```

## 🚀 Quick Start

### Installation

```bash
# Clone or download the repository
cd Abdomin

python -m venv venv  

venv\scripts\activate
# Install dependencies
pip install -r requirements.txt
```

### Run Web Interface

```bash
python web_app.py
```
Open your browser to `http://localhost:7860`

### Run REST API

```bash
python flask_api.py
```
API available at `http://localhost:5000`

### Quick Prediction

```python
from app_integration import AbdominalTraumaDetector

# Load model
detector = AbdominalTraumaDetector("model/best_model.pth")

# Predict on an image
result = detector.predict_single("path/to/image.png", is_dicom=False)

# Or predict on DICOM
result = detector.predict_single("path/to/scan.dcm", is_dicom=True)

print(f"Bowel Injury: {result['bowel_injury']['probability']:.1%}")
print(f"Mesenteric Injury: {result['mesenteric_injury']['probability']:.1%}")
```

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info and available endpoints |
| `/health` | GET | Check API health status |
| `/predict` | POST | Upload PNG/JPG for prediction |
| `/predict/dicom` | POST | Upload DICOM for prediction |

### Example API Usage

```bash
# Predict on image
curl -X POST -F "file=@image.png" http://localhost:5000/predict

# Check health
curl http://localhost:5000/health
```

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| Architecture | EfficientNet-B4 |
| Input Size | 384 × 384 |
| Output Classes | 2 (bowel_injury, mesenteric_injury) |
| Best AUC | 0.705 |
| Dropout | 0.4 |

### CT Windowing

The model uses three CT windows for preprocessing:
- **Soft Tissue**: Center 40, Width 400
- **Bowel**: Center 50, Width 150
- **Vascular**: Center 100, Width 300

## 📊 Dataset

This project uses the [RSNA 2023 Abdominal Trauma Detection](https://www.kaggle.com/competitions/rsna-2023-abdominal-trauma-detection) dataset from Kaggle.

## ⚠️ Disclaimer

This is an AI-based prediction system for research and educational purposes. **Always consult a qualified medical professional for clinical diagnosis.** This tool should not be used as the sole basis for medical decisions.

## 📝 License

This project is for educational and research purposes.

## 🙏 Acknowledgments

- RSNA (Radiological Society of North America) for the dataset
- Kaggle for hosting the competition
- PyTorch and timm library for deep learning infrastructure
