"""Generate training-curve and qualitative-result figures from real run logs.

Reads results/convergence_log.json (real CPU run) and produces:
* fig_training_curve: supervised loss + IoU/F1 over epochs;
* fig_qualitative: input / prediction / GT overlay for a few test images using
  the best checkpoint saved during the convergence run.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch

from dataset import read_split, fuse_mask
from model import LSFNet

OUT = '../figures'
os.makedirs(OUT, exist_ok=True)

# ---- training curve ----
log = json.load(open('../results/convergence_log.json'))
curve = log['curve']
epochs = [c['epoch'] for c in curve]
sup = [c['sup_loss'] for c in curve]
iou = [c['iou'] for c in curve]
f1 = [c['f1'] for c in curve]
pd = [c['pd'] for c in curve]

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(epochs, sup, color='#C0504D', lw=2)
axes[0].set_title('Supervised loss vs epoch'); axes[0].set_xlabel('epoch'); axes[0].set_ylabel('BCE+Soft-IoU loss')
axes[1].plot(epochs, iou, color='#4A6FA5', lw=2, label='IoU')
axes[1].plot(epochs, f1, color='#5BA673', lw=2, label='F1')
axes[1].set_title('IoU / F1 vs epoch'); axes[1].set_xlabel('epoch'); axes[1].legend()
axes[2].plot(epochs, pd, color='#7B6BA8', lw=2)
axes[2].set_title('Pd vs epoch'); axes[2].set_xlabel('epoch'); axes[2].set_ylabel('Pd')
for a in axes: a.grid(alpha=0.3)
fig.suptitle('Supervised-backbone convergence proof on real SIRST subset (CPU, img_size=128, 40-train/20-test)', fontsize=11)
fig.tight_layout(rect=[0,0,1,0.95])
fig.savefig(f'{OUT}/fig_training_curve.png', dpi=200, bbox_inches='tight')
print('saved fig_training_curve.png')

# ---- qualitative ----
ckpt_path = '../results/convergence_log_best.pt'
device = torch.device('cpu')
model = LSFNet().to(device)
img_size = 128
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck['teacher'])
    model.eval()
    names = read_split('../data/test.txt')[:4]
    fig2, axes = plt.subplots(4, 4, figsize=(11, 11))
    for i, name in enumerate(names):
        img = Image.open(f'../data/sirst_images/{name}.png').convert('L')
        img = img.resize((img_size, img_size), Image.BILINEAR)
        gt = fuse_mask('../data/sirst_masks', name).resize((img_size, img_size), Image.NEAREST)
        gt_b = np.array(gt) > 127
        import torchvision.transforms.functional as TF
        with torch.no_grad():
            x = TF.to_tensor(img).unsqueeze(0)
            prob = torch.sigmoid(model(x))[0,0].numpy()
        pred_b = prob > 0.5
        cols = [img, prob, pred_b, gt_b]
        titles = ['input', 'pred prob', 'pred (>0.5)', 'GT']
        for j in range(4):
            ax = axes[i, j]
            data = cols[j]
            if isinstance(data, np.ndarray) and data.dtype==bool:
                ax.imshow(data, cmap='gray')
            elif j==1:
                ax.imshow(data, cmap='magma', vmin=0, vmax=1)
            else:
                ax.imshow(data, cmap='gray')
            ax.set_title(titles[j], fontsize=9); ax.axis('off')
    fig2.suptitle('Qualitative results (best CPU checkpoint, supervised backbone)', fontsize=11)
    fig2.tight_layout(rect=[0,0,1,0.97])
    fig2.savefig(f'{OUT}/fig_qualitative.png', dpi=200, bbox_inches='tight')
    print('saved fig_qualitative.png')
else:
    print('no checkpoint yet; qualitative skipped')
