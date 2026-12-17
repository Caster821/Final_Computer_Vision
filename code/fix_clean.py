import os
import cv2
import shutil
import numpy as np

# ============================================================
# CHANGE THIS MODE TO: "blur", "noise", "lowlight", or "compression"
MODE = "compression" 
# ============================================================

CLEAN_DIR = os.path.expanduser("~/datasets/d01_deposit1_low_light_undistorted")
OUTPUT_DIR = os.path.expanduser(f"~/datasets/d01_clean_fixed_{MODE}")

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
shutil.copytree(CLEAN_DIR, OUTPUT_DIR, ignore=shutil.ignore_patterns('images'))
os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)

def apply_fix(image_path, save_path, mode):
    img = cv2.imread(image_path)
    if mode == "blur":
        psf = np.ones((5, 5)) / 25
        fixed = cv2.filter2D(img, -1, psf)
    elif mode == "noise":
        fixed = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    elif mode == "lowlight":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        fixed = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    elif mode == "compression":
        fixed = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(save_path, fixed)

images_dir = os.path.join(CLEAN_DIR, "images")
for img_name in os.listdir(images_dir):
    if not img_name.endswith(('.jpg', '.png', '.jpeg')): continue
    src = os.path.join(images_dir, img_name)
    dst = os.path.join(OUTPUT_DIR, "images", img_name)
    if "frame_train" in img_name:
        apply_fix(src, dst, mode=MODE)
    else:
        shutil.copy(src, dst)

print(f"Clean + Fixed ({MODE}) dataset saved to {OUTPUT_DIR}")
