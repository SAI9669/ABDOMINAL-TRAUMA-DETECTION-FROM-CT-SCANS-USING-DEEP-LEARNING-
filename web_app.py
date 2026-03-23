"""
RSNA Abdominal Trauma Detection - Web App
==========================================
Simple web interface using Gradio.

Install: pip install gradio pydicom timm torch
Run: python web_app.py
"""

import gradio as gr
import torch
import numpy as np
import cv2
from pathlib import Path
import tempfile
import os

# Import from our integration module
from app_integration import AbdominalTraumaDetector, preprocess_dicom, preprocess_png_or_jpg

# ============================================================
# GLOBAL: Load model once at startup
# ============================================================
MODEL_PATH = "model/best_model.pth"  # Path to your trained model

detector = None

def load_model():
    global detector
    if detector is None:
        detector = AbdominalTraumaDetector(MODEL_PATH)
    return detector


# ============================================================
# PREDICTION FUNCTIONS
# ============================================================

def predict_image(image):
    """Predict on uploaded image (PNG/JPG)."""
    if image is None:
        return "Please upload an image"
    
    det = load_model()
    
    # Save temp file
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        temp_path = f.name
        cv2.imwrite(temp_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    try:
        result = det.predict_single(temp_path, is_dicom=False)
        
        bowel_prob = result['bowel_injury']['probability']
        mes_prob = result['mesenteric_injury']['probability']
        
        output = f"""
## 🔍 Analysis Results

### Bowel Injury
- **Probability:** {bowel_prob:.1%}
- **Status:** {'🔴 POSITIVE' if bowel_prob > 0.5 else '🟢 NEGATIVE'}

### Mesenteric Injury  
- **Probability:** {mes_prob:.1%}
- **Status:** {'🔴 POSITIVE' if mes_prob > 0.5 else '🟢 NEGATIVE'}

---
*Note: This is an AI prediction. Always consult a medical professional.*
"""
        return output
    finally:
        os.unlink(temp_path)


def predict_dicom(file):
    """Predict on uploaded DICOM file."""
    if file is None:
        return "Please upload a DICOM file"
    
    det = load_model()
    
    try:
        result = det.predict_single(file.name, is_dicom=True)
        
        bowel_prob = result['bowel_injury']['probability']
        mes_prob = result['mesenteric_injury']['probability']
        
        output = f"""
## 🔍 DICOM Analysis Results

### Bowel Injury
- **Probability:** {bowel_prob:.1%}
- **Status:** {'🔴 POSITIVE' if bowel_prob > 0.5 else '🟢 NEGATIVE'}

### Mesenteric Injury  
- **Probability:** {mes_prob:.1%}
- **Status:** {'🔴 POSITIVE' if mes_prob > 0.5 else '🟢 NEGATIVE'}

---
*Note: This is an AI prediction. Always consult a medical professional.*
"""
        return output
    except Exception as e:
        return f"Error processing DICOM: {str(e)}"


# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(title="Abdominal Trauma Detection") as app:
    gr.Markdown("""
    # 🏥 Abdominal Trauma Detection AI
    
    Upload a CT scan image to detect **bowel injury** and **mesenteric injury**.
    
    This model was trained on the RSNA 2023 Abdominal Trauma Detection dataset.
    """)
    
    with gr.Tabs():
        # Tab 1: Regular images
        with gr.TabItem("📷 Image Upload"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(label="Upload CT Image (PNG/JPG)")
                    image_btn = gr.Button("🔍 Analyze", variant="primary")
                with gr.Column():
                    image_output = gr.Markdown(label="Results")
            
            image_btn.click(predict_image, inputs=image_input, outputs=image_output)
        
        # Tab 2: DICOM files
        with gr.TabItem("🏥 DICOM Upload"):
            with gr.Row():
                with gr.Column():
                    dicom_input = gr.File(label="Upload DICOM File (.dcm)")
                    dicom_btn = gr.Button("🔍 Analyze", variant="primary")
                with gr.Column():
                    dicom_output = gr.Markdown(label="Results")
            
            dicom_btn.click(predict_dicom, inputs=dicom_input, outputs=dicom_output)
    
    gr.Markdown("""
    ---
    ### ⚠️ Disclaimer
    This is a research tool and should NOT be used for clinical diagnosis.
    Always consult qualified medical professionals for medical decisions.
    """)


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Abdominal Trauma Detection Web App")
    print("="*50)
    print("\nMake sure 'best_model.pth' is in the same folder!")
    print("\nOpening browser...\n")
    
    app.launch(
        share=False,        # Set True to create public link
        server_port=7860,   # Default Gradio port
        inbrowser=True      # Auto-open browser
    )
