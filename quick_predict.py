"""Quick prediction on a single image"""
import sys
sys.path.insert(0, 'G:/Abdomin')

from app_integration import AbdominalTraumaDetector

# Load model
MODEL_PATH = "G:/Abdomin/model/best_model.pth"
detector = AbdominalTraumaDetector(MODEL_PATH)

# Predict on the image (you can change this path)
import os
# Find the most recent image in common locations
image_paths = [
    "G:/Abdomin/test_images",
    "C:/Users",
]

# For now, let's test with the synthetic images
test_dir = "G:/Abdomin/test_images"
if os.path.exists(test_dir):
    images = [f for f in os.listdir(test_dir) if f.endswith('.png')]
    if images:
        img_path = os.path.join(test_dir, images[0])
        print(f"Testing with: {img_path}")
        result = detector.predict_single(img_path, is_dicom=False)
        print(f"\n{'='*50}")
        print("PREDICTION RESULTS")
        print('='*50)
        print(f"\nBowel Injury:")
        print(f"  Probability: {result['bowel_injury']['probability']:.1%}")
        print(f"  Prediction:  {result['bowel_injury']['prediction']}")
        print(f"\nMesenteric Injury:")
        print(f"  Probability: {result['mesenteric_injury']['probability']:.1%}")
        print(f"  Prediction:  {result['mesenteric_injury']['prediction']}")
