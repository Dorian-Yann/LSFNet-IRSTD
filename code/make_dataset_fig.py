"""Generate the dataset-example figure for the paper from real SIRST data.

Shows raw infrared images with their ground-truth target masks, plus a zoomed
inset of the target region, to convey the "dim and tiny" nature of the task.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from dataset import read_split, fuse_mask

OUT = '../figures'
os.makedirs(OUT, exist_ok=True)

names = read_split('../data/test.txt')[:4]
fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))

for i, name in enumerate(names):
    img = Image.open(f'../data/sirst_images/{name}.png').convert('L')
    mask = fuse_mask('../data/sirst_masks', name)
    marr = np.array(mask) > 127
    ys, xs = np.where(marr)
    cx, cy = (xs.mean(), ys.mean()) if len(xs) else (img.size[0]/2, img.size[1]/2)

    ax = axes[0, i]
    ax.imshow(img, cmap='gray')
    rect = plt.Rectangle((cx-18, cy-18), 36, 36, edgecolor='red',
                         facecolor='none', linewidth=1.2)
    ax.add_patch(rect)
    ax.set_title(f'{name}', fontsize=10)
    ax.axis('off')

    ax2 = axes[1, i]
    ax2.imshow(img, cmap='gray')
    # overlay GT mask in red
    overlay = np.zeros((*marr.shape, 4), dtype=float)
    overlay[..., 0] = 1.0
    overlay[..., 3] = marr * 0.85
    ax2.imshow(overlay)
    ax2.set_xlim(cx-25, cx+25); ax2.set_ylim(cy+25, cy-25)
    ax2.set_title('zoomed + GT mask (red)', fontsize=9)
    ax2.axis('off')

fig.suptitle('SIRST (NUAA-SIRST) dataset examples: infrared images with ground-truth masks',
             fontsize=12, y=0.98)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f'{OUT}/fig_dataset_examples.png', dpi=200, bbox_inches='tight')
print('saved fig_dataset_examples.png')
