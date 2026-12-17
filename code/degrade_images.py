import os
import cv2
import numpy as np
import shutil

# --- CONFIGURATION ---
CLEAN_SCENE_DIR = os.path.expanduser("~/datasets/d01_deposit1_low_light_undistorted")
OUTPUT_DIR = os.path.expanduser("~/datasets/d01_degraded_compression")

# Create output directory structure (copying COLMAP files)
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
shutil.copytree(CLEAN_SCENE_DIR, OUTPUT_DIR, ignore=shutil.ignore_patterns('images'))

os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)

def apply_degradation(image_path, save_path, mode="compression"):
    img = cv2.imread(image_path)
    
    if mode == "blur":
        # Motion blur (kernel size 15)
        kernel = np.zeros((15, 15))
        kernel[7, :] = np.ones(15)
        kernel = kernel / 15
        degraded = cv2.filter2D(img, -1, kernel)
        
    elif mode == "noise":
        # Gaussian-Poisson noise
        noise = np.random.normal(0, 25, img.shape).astype(np.float32)
        degraded = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
    elif mode == "lowlight":
        # Darken by 0.25 and add noise
        degraded = (img * 0.25).astype(np.uint8)
        noise = np.random.normal(0, 15, img.shape).astype(np.float32)
        degraded = np.clip(degraded.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
    elif mode == "compression":
        # JPEG compression (quality 10)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 10]
        result, encimg = cv2.imencode('.jpg', img, encode_param)
        degraded = cv2.imdecode(encimg, 1)
    
    cv2.imwrite(save_path, degraded)

# Apply degradation to all training images (keep eval images clean!)
images_dir = os.path.join(CLEAN_SCENE_DIR, "images")
for img_name in os.listdir(images_dir):
    if not img_name.endswith(('.jpg', '.png', '.jpeg')):
        continue
    
    src_path = os.path.join(images_dir, img_name)
    dst_path = os.path.join(OUTPUT_DIR, "images", img_name)
    
    # Only degrade training frames (names starting with frame_train)
    if "frame_train" in img_name:
        apply_degradation(src_path, dst_path, mode="compression") # Change mode to test different degradations
    else:
        # Keep eval frames clean
        shutil.copy(src_path, dst_path)

print(f"Degraded dataset saved to {OUTPUT_DIR}")
