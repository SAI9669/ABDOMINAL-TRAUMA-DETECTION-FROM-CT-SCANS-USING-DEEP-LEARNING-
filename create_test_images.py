"""
Generate Test Images for Abdominal Trauma Detection
====================================================
Creates synthetic CT-like test images to verify your model works.
"""

import numpy as np
import cv2
import os

# Create test_images folder
os.makedirs("test_images", exist_ok=True)

def create_ct_like_image(filename, add_anomaly=False):
    """Create a synthetic CT-like abdominal image."""
    
    # Base: dark background (like CT)
    img = np.zeros((384, 384), dtype=np.float32)
    
    # Add elliptical body outline
    cv2.ellipse(img, (192, 192), (150, 120), 0, 0, 360, 0.3, -1)
    
    # Add some organ-like structures
    # Liver area (right side)
    cv2.ellipse(img, (280, 160), (60, 50), 20, 0, 360, 0.5, -1)
    
    # Spleen area (left side)
    cv2.ellipse(img, (100, 170), (40, 35), -15, 0, 360, 0.45, -1)
    
    # Kidneys
    cv2.ellipse(img, (90, 200), (25, 40), 10, 0, 360, 0.4, -1)
    cv2.ellipse(img, (294, 200), (25, 40), -10, 0, 360, 0.4, -1)
    
    # Spine (bright, central)
    cv2.ellipse(img, (192, 280), (20, 25), 0, 0, 360, 0.8, -1)
    
    # Bowel loops (center)
    for i in range(5):
        x = 150 + np.random.randint(-30, 50)
        y = 180 + np.random.randint(-20, 40)
        cv2.ellipse(img, (x, y), (20 + np.random.randint(10), 15 + np.random.randint(10)), 
                   np.random.randint(180), 0, 360, 0.25 + np.random.random() * 0.15, -1)
    
    if add_anomaly:
        # Add bright spots (simulating injury/bleeding)
        for _ in range(3):
            x = 150 + np.random.randint(-40, 60)
            y = 180 + np.random.randint(-30, 50)
            cv2.circle(img, (x, y), np.random.randint(5, 15), 0.7 + np.random.random() * 0.2, -1)
        
        # Add some irregular bright areas
        pts = np.array([[160, 170], [180, 160], [200, 175], [190, 190], [165, 185]], np.int32)
        cv2.fillPoly(img, [pts], 0.6)
    
    # Add noise (realistic CT appearance)
    noise = np.random.normal(0, 0.05, img.shape).astype(np.float32)
    img = np.clip(img + noise, 0, 1)
    
    # Slight blur
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    # Convert to uint8
    img_uint8 = (img * 255).astype(np.uint8)
    
    # Save
    cv2.imwrite(filename, img_uint8)
    print(f"✅ Created: {filename}")
    
    return img_uint8


# ============================================================
# CREATE TEST IMAGES
# ============================================================

print("🏥 Creating test CT-like images...\n")

# Normal images (no injury)
create_ct_like_image("test_images/normal_1.png", add_anomaly=False)
create_ct_like_image("test_images/normal_2.png", add_anomaly=False)
create_ct_like_image("test_images/normal_3.png", add_anomaly=False)

# Images with simulated anomalies
create_ct_like_image("test_images/anomaly_1.png", add_anomaly=True)
create_ct_like_image("test_images/anomaly_2.png", add_anomaly=True)
create_ct_like_image("test_images/anomaly_3.png", add_anomaly=True)

print("\n" + "="*50)
print("✅ Test images created in 'test_images/' folder")
print("="*50)
print("\nFiles created:")
print("  - normal_1.png, normal_2.png, normal_3.png (no injury)")
print("  - anomaly_1.png, anomaly_2.png, anomaly_3.png (simulated injury)")
print("\n📌 To test your model:")
print("  python web_app.py")
print("  Then upload any of these test images!")
