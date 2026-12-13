"""Generate the semi-supervised comparison figure (freq vs plain) from real logs."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

OUT = '../figures'
freq = json.load(open('../results/ssl_freq.json'))
plain = json.load(open('../results/ssl_plain.json'))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for key, ax, title in [('iou', axes[0], 'IoU vs epoch'),
                       ('f1', axes[1], 'F1 vs epoch'),
                       ('pd', axes[2], 'Pd vs epoch')]:
    ax.plot([c['epoch'] for c in freq['curve']], [c[key] for c in freq['curve']],
            color='#4A6FA5', lw=2, label='SSL + freq conf (proposed)')
    ax.plot([c['epoch'] for c in plain['curve']], [c[key] for c in plain['curve']],
            color='#C0504D', lw=2, ls='--', label='SSL plain consistency (ablation)')
    ax.set_title(title); ax.set_xlabel('epoch'); ax.grid(alpha=0.3); ax.legend(fontsize=8)

fig.suptitle('Semi-supervised ablation on real SIRST subset (30% labels, CPU, img_size=128, 60-train/20-test)',
             fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(f'{OUT}/fig_ssl_ablation.png', dpi=200, bbox_inches='tight')
print('saved fig_ssl_ablation.png')
