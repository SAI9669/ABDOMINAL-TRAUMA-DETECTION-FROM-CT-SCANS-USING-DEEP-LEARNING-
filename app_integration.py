"""
RSNA Abdominal Trauma Detection - Model Integration
====================================================
Use your trained model in any Python application.
"""

import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path
import timm

# ============================================================
# 1. MODEL DEFINITION (must match training)
# ============================================================

class InjuryClassifier(nn.Module):
    def __init__(self, model_name='efficientnet_b4', num_classes=2, dropout=0.4):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        num_features = self.backbone.num_features
        
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features)


# ============================================================
# 2. PREPROCESSING FUNCTIONS
# ============================================================

def apply_window(img, center, width):
    """Apply CT windowing."""
    lower = center - width / 2
    upper = center + width / 2
    img = np.clip(img, lower, upper)
    return (img - lower) / (upper - lower)


def preprocess_dicom(dicom_path, image_size=(384, 384)):
    """
    Load and preprocess a single DICOM file.
    Returns a 3-channel image (soft tissue, bowel, vascular windows).
    """
    import pydicom
    
    dcm = pydicom.dcmread(dicom_path)
    if dcm.file_meta.TransferSyntaxUID.is_compressed:
        dcm.decompress()
    
    # Convert to Hounsfield Units
    pixels = dcm.pixel_array.astype(np.float32)
    slope = float(getattr(dcm, 'RescaleSlope', 1))
    intercept = float(getattr(dcm, 'RescaleIntercept', 0))
    hu = pixels * slope + intercept
    
    # Create 3-channel image with different windows
    soft = apply_window(hu, 40, 400)    # Soft tissue
    bowel = apply_window(hu, 50, 150)   # Bowel
    vasc = apply_window(hu, 100, 300)   # Vascular
    
    img = np.stack([soft, bowel, vasc], axis=-1).astype(np.float32)
    img = cv2.resize(img, image_size)
    
    return img


def preprocess_png_or_jpg(image_path, image_size=(384, 384)):
    """
    Alternative: Load a regular image (PNG/JPG).
    Assumes grayscale CT image already windowed.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    img = cv2.resize(img, image_size)
    img = img.astype(np.float32) / 255.0
    
    # Stack to 3 channels
    img = np.stack([img, img, img], axis=-1)
    return img


def prepare_for_model(image):
    """
    Normalize and convert to tensor for model input.
    Input: numpy array (H, W, 3)
    Output: tensor (1, 3, H, W)
    """
    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    
    image = (image - mean) / std
    image = image.transpose(2, 0, 1)  # HWC -> CHW
    image = torch.tensor(image, dtype=torch.float32)
    image = image.unsqueeze(0)  # Add batch dimension
    
    return image


# ============================================================
# 3. PREDICTION CLASS
# ============================================================

class AbdominalTraumaDetector:
    """
    Easy-to-use class for making predictions.
    """
    
    def __init__(self, model_path, device=None):
        """
        Initialize the detector.
        
        Args:
            model_path: Path to best_model.pth
            device: 'cuda' or 'cpu' (auto-detected if None)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self.model = InjuryClassifier(model_name='efficientnet_b4')
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded on {self.device}")
    
    def predict_single(self, image_path, is_dicom=True):
        """
        Predict on a single image.
        
        Args:
            image_path: Path to DICOM or image file
            is_dicom: True for DICOM, False for PNG/JPG
        
        Returns:
            dict with probabilities and predictions
        """
        # Load and preprocess
        if is_dicom:
            image = preprocess_dicom(image_path)
        else:
            image = preprocess_png_or_jpg(image_path)
        
        tensor = prepare_for_model(image).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(tensor)
            probs = torch.sigmoid(output).cpu().numpy()[0]
        
        return {
            'bowel_injury': {
                'probability': float(probs[0]),
                'prediction': 'POSITIVE' if probs[0] > 0.5 else 'NEGATIVE'
            },
            'mesenteric_injury': {
                'probability': float(probs[1]),
                'prediction': 'POSITIVE' if probs[1] > 0.5 else 'NEGATIVE'
            }
        }
    
    def predict_series(self, dicom_folder, num_slices=15):
        """
        Predict on a CT series (folder of DICOMs).
        Uses multiple slices and max projection like training.
        
        Args:
            dicom_folder: Path to folder containing DICOM files
            num_slices: Number of slices to sample
        
        Returns:
            dict with probabilities and predictions
        """
        folder = Path(dicom_folder)
        dicom_files = sorted(list(folder.glob('*.dcm')))
        
        if len(dicom_files) == 0:
            raise ValueError(f"No DICOM files found in {dicom_folder}")
        
        # Sample slices (focus on middle portion)
        n_files = len(dicom_files)
        start_idx = n_files // 4
        end_idx = 3 * n_files // 4
        
        if end_idx - start_idx < num_slices:
            indices = np.linspace(0, n_files - 1, num_slices, dtype=int)
        else:
            indices = np.linspace(start_idx, end_idx - 1, num_slices, dtype=int)
        
        # Load multiple slices
        slices = []
        for i in indices:
            try:
                img = preprocess_dicom(str(dicom_files[i]))
                if img.max() > 0:
                    slices.append(img)
            except Exception as e:
                print(f"Warning: Failed to load {dicom_files[i]}: {e}")
        
        if len(slices) == 0:
            raise ValueError("Could not load any slices")
        
        # Max projection (same as training)
        image = np.max(np.array(slices), axis=0)
        tensor = prepare_for_model(image).to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(tensor)
            probs = torch.sigmoid(output).cpu().numpy()[0]
        
        return {
            'bowel_injury': {
                'probability': float(probs[0]),
                'prediction': 'POSITIVE' if probs[0] > 0.5 else 'NEGATIVE'
            },
            'mesenteric_injury': {
                'probability': float(probs[1]),
                'prediction': 'POSITIVE' if probs[1] > 0.5 else 'NEGATIVE'
            },
            'slices_used': len(slices)
        }


# ============================================================
# 4. EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":
    # Example usage
    MODEL_PATH = "model/best_model.pth"  # Your downloaded model
    
    # Initialize detector
    detector = AbdominalTraumaDetector(MODEL_PATH)
    
    # Option 1: Predict on single DICOM
    # result = detector.predict_single("path/to/slice.dcm", is_dicom=True)
    
    # Option 2: Predict on CT series (folder of DICOMs)
    # result = detector.predict_series("path/to/patient/series/")
    
    # Option 3: Predict on regular image (PNG/JPG)
    # result = detector.predict_single("path/to/image.png", is_dicom=False)
    
    print("\n📋 Example output format:")
    print({
        'bowel_injury': {'probability': 0.23, 'prediction': 'NEGATIVE'},
        'mesenteric_injury': {'probability': 0.67, 'prediction': 'POSITIVE'}
    })
