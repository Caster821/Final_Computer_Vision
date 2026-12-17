# Computer Vision Project: 3DGS + Image Degradation

## Requirements
- PyTorch 2.5.1+cu121
- OpenCV, scikit-image, lpips
- Official 3DGS repo: github.com/graphdeco-inria/gaussian-splatting

## Pipeline
1. Generate degraded datasets: `python degrade_images.py`
2. Generate fixed datasets: `python fix_images.py`
3. Generate control datasets: `python fix_clean.py`
4. Train each condition: `python train.py -s <dataset> --iterations 30000 --eval --save_iterations 30000`
5. Render: `python render.py -m output/<id> --iteration 30000`
6. Extract metrics: `python extract_metrics_v2.py`
7. Plot results: `python plot_results.py`
