import os
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
import lpips
import torch

# --- CONFIGURATION ---
RUN_FOLDERS = {
    "Clean + Blur Fix": "./output/f2401a81-1",
}

loss_fn_vgg = lpips.LPIPS(net='vgg').cuda()

def compute_metrics(gt_path, render_path):
    gt = cv2.imread(gt_path)
    render = cv2.imread(render_path)
    if gt is None or render is None:
        return None
    if gt.shape != render.shape:
        render = cv2.resize(render, (gt.shape[1], gt.shape[0]))
    
    # PSNR & SSIM on full resolution
    mse = np.mean((gt.astype(np.float32) - render.astype(np.float32)) ** 2)
    psnr_val = 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)
    ssim_val = ssim(gt, render, channel_axis=2, data_range=255)
    
    # LPIPS on 512x512 (to avoid OOM)
    gt_small = cv2.resize(gt, (512, 512))
    render_small = cv2.resize(render, (512, 512))
    gt_t = torch.from_numpy(gt_small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda() * 2 - 1
    render_t = torch.from_numpy(render_small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda() * 2 - 1
    with torch.no_grad():
        lpips_val = loss_fn_vgg(gt_t, render_t).item()
    
    return psnr_val, ssim_val, lpips_val

print(f"{'Condition':<18} | {'PSNR':<8} | {'SSIM':<8} | {'LPIPS':<8} | {'Count':<6}")
print("-" * 65)

for name, folder in RUN_FOLDERS.items():
    render_dir = os.path.join(folder, "test", "ours_30000", "renders")
    gt_dir = os.path.join(folder, "test", "ours_30000", "gt")
    
    if not os.path.exists(render_dir) or not os.path.exists(gt_dir):
        print(f"{name:<18} | SKIP: Missing renders/ or gt/")
        continue
    
    psnr_list, ssim_list, lpips_list = [], [], []
    
    render_files = sorted(os.listdir(render_dir))
    for img_name in render_files:
        if not img_name.endswith(('.jpg', '.png', '.jpeg')):
            continue
        
        render_path = os.path.join(render_dir, img_name)
        gt_path = os.path.join(gt_dir, img_name)
        
        if not os.path.exists(gt_path):
            print(f"  [MISS] No GT for {img_name}")
            continue
        
        result = compute_metrics(gt_path, render_path)
        if result:
            p, s, l = result
            psnr_list.append(p)
            ssim_list.append(s)
            lpips_list.append(l)
    
    if psnr_list:
        print(f"{name:<18} | {np.mean(psnr_list):.4f}  | {np.mean(ssim_list):.4f}  | {np.mean(lpips_list):.4f}  | {len(psnr_list)}")
    else:
        print(f"{name:<18} | No valid pairs found")
