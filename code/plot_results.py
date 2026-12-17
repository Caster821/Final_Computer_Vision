import matplotlib.pyplot as plt
import numpy as np

conditions = [
    'Baseline', 
    'Blur\n(Degraded)', 'Blur\n(Fixed)',
    'Noise\n(Degraded)', 'Noise\n(Fixed)',
    'LowLight\n(Degraded)', 'LowLight\n(Fixed)',
    'Compress\n(Degraded)', 'Compress\n(Fixed)',
    'Clean+Wiener', 'Clean+NLM', 'Clean+CLAHE', 'Clean+Blur'
]

psnr = [13.97, 18.91, 20.43, 15.44, 16.51, 26.63, 23.41, 16.37, 17.21, 17.05, 15.23, 14.25, 15.70]
ssim = [0.10, 0.23, 0.31, 0.12, 0.15, 0.41, 0.32, 0.16, 0.18, 0.18, 0.12, 0.17, 0.14]

fig, ax1 = plt.subplots(figsize=(16, 6))
x = np.arange(len(conditions))

# Plot PSNR on the left axis
ax1.bar(x - 0.2, psnr, 0.4, label='PSNR (higher is better)', color='steelblue')
ax1.set_ylabel('PSNR (dB)', color='steelblue')
ax1.tick_params(axis='y', labelcolor='steelblue')
ax1.set_xticks(x)
ax1.set_xticklabels(conditions, rotation=45, ha='right')

# Plot SSIM on the right axis
ax2 = ax1.twinx()
ax2.bar(x + 0.2, ssim, 0.4, label='SSIM (higher is better)', color='coral')
ax2.set_ylabel('SSIM', color='coral')
ax2.tick_params(axis='y', labelcolor='coral')

plt.title('3DGS Reconstruction Quality: Degradations, Fixes, and Control Experiments')
fig.tight_layout()
plt.savefig('cv_project/results_chart_final.png', dpi=150)
plt.show()
