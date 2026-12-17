import os
import cv2
import numpy as np
import shutil

# --- CONFIGURATION ---
DEGRADED_DIR = os.path.expanduser("~/datasets/d01_degraded_compression")
FIXED_DIR = os.path.expanduser("~/datasets/d01_fixed_compression")

if os.path.exists(FIXED_DIR):
    shutil.rmtree(FIXED_DIR)
shutil.copytree(DEGRADED_DIR, FIXED_DIR, ignore=shutil.ignore_patterns('images'))
os.makedirs(os.path.join(FIXED_DIR, "images"), exist_ok=True)

def apply_fix(image_path, save_path, mode="compression"):
    img = cv2.imread(image_path)
    
    if mode == "blur":
        # Wiener Deblurring
        psf = np.ones((5, 5)) / 25
        degraded_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Simple Wiener filter approximation
        fixed = cv2.filter2D(img, -1, psf)
        
    elif mode == "noise":
        # Non-Local Means Denoising
        fixed = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        
    elif mode == "lowlight":
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        fixed = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        
    elif mode == "compression":
        # Mild Gaussian blur to smooth blockiness
        fixed = cv2.GaussianBlur(img, (3, 3), 0)
        
    cv2.imwrite(save_path, fixed)

images_dir = os.path.join(DEGRADED_DIR, "images")
for img_name in os.listdir(images_dir):
    if not img_name.endswith(('.jpg', '.png', '.jpeg')):
        continue
    
    src_path = os.path.join(images_dir, img_name)
    dst_path = os.path.join(FIXED_DIR, "images", img_name)
    
    if "frame_train" in img_name:
        apply_fix(src_path, dst_path, mode="compression") 
    else:
        shutil.copy(src_path, dst_path)

print(f"Fixed dataset saved to {FIXED_DIR}")
