"""
RSNA Abdominal Trauma Detection - Flask API
============================================
REST API for integration with any application.

Install: pip install flask pydicom timm torch
Run: python flask_api.py
"""

from flask import Flask, request, jsonify
import torch
import tempfile
import os
from werkzeug.utils import secure_filename

from app_integration import AbdominalTraumaDetector

# ============================================================
# SETUP
# ============================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

MODEL_PATH = "best_model.pth"  # Update this!
detector = None

def get_detector():
    global detector
    if detector is None:
        detector = AbdominalTraumaDetector(MODEL_PATH)
    return detector


# ============================================================
# API ENDPOINTS
# ============================================================

@app.route('/')
def home():
    return jsonify({
        'name': 'Abdominal Trauma Detection API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Upload image for prediction',
            '/predict/dicom': 'POST - Upload DICOM for prediction',
            '/health': 'GET - Check API status'
        }
    })


@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_loaded': detector is not None})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict on uploaded image (PNG/JPG).
    
    Usage:
        curl -X POST -F "file=@image.png" http://localhost:5000/predict
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Save temp file
    filename = secure_filename(file.filename)
    temp_path = os.path.join(tempfile.gettempdir(), filename)
    file.save(temp_path)
    
    try:
        det = get_detector()
        result = det.predict_single(temp_path, is_dicom=False)
        
        return jsonify({
            'success': True,
            'predictions': {
                'bowel_injury': {
                    'probability': result['bowel_injury']['probability'],
                    'prediction': result['bowel_injury']['prediction']
                },
                'mesenteric_injury': {
                    'probability': result['mesenteric_injury']['probability'],
                    'prediction': result['mesenteric_injury']['prediction']
                }
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


@app.route('/predict/dicom', methods=['POST'])
def predict_dicom():
    """
    Predict on uploaded DICOM file.
    
    Usage:
        curl -X POST -F "file=@slice.dcm" http://localhost:5000/predict/dicom
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Save temp file
    filename = secure_filename(file.filename)
    temp_path = os.path.join(tempfile.gettempdir(), filename)
    file.save(temp_path)
    
    try:
        det = get_detector()
        result = det.predict_single(temp_path, is_dicom=True)
        
        return jsonify({
            'success': True,
            'predictions': {
                'bowel_injury': {
                    'probability': result['bowel_injury']['probability'],
                    'prediction': result['bowel_injury']['prediction']
                },
                'mesenteric_injury': {
                    'probability': result['mesenteric_injury']['probability'],
                    'prediction': result['mesenteric_injury']['prediction']
                }
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


# ============================================================
# RUN
# ============================================================

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Abdominal Trauma Detection API")
    print("="*50)
    print("\nEndpoints:")
    print("  GET  /         - API info")
    print("  GET  /health   - Health check")
    print("  POST /predict  - Predict on image")
    print("  POST /predict/dicom - Predict on DICOM")
    print("\nExample:")
    print('  curl -X POST -F "file=@image.png" http://localhost:5000/predict')
    print("\n")
    
    # Pre-load model
    get_detector()
    
    app.run(host='0.0.0.0', port=5000, debug=False)
