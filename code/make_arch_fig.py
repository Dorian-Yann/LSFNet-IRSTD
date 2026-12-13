"""Corrected LSFNet architecture diagram (encoder left->right, decoder right
of encoder, skips vertical, head at far right after upsampling to H)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import os

OUT = '../figures'
os.makedirs(OUT, exist_ok=True)
fig, ax = plt.subplots(figsize=(13, 6.8))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.8); ax.axis('off')

def box(x, y, w, h, text, fc, fs=9, ec='black'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                facecolor=fc, edgecolor=ec, linewidth=1.1))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs)

def arrow(x1, y1, x2, y2, dashed=False, color='#333333'):
    ls = '--' if dashed else '-'
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=13, color=color, linewidth=1.2,
                                 linestyle=ls))

C_IN='#FDE68A'; C_STEM='#FCA5A5'; C_CDBR='#93C5FD'; C_SKIP='#A7F3D0'; C_HEAD='#FBCFE8'

# Encoder bottom row
box(0.2, 2.4, 1.1, 1.0, 'Input\n1×H×W', C_IN)
box(1.7, 2.4, 1.6, 1.0, 'Haar Stem\n(LL,LH,HL,HH)\n4C, H/2', C_STEM)
enc_x=[3.8,5.6,7.4,9.2]; enc_lab=['CDBR 64\nH/2','CDBR 96\nH/4','CDBR 144\nH/8','CDBR 216\nH/16']
enc_c=[]
for x,l in zip(enc_x,enc_lab):
    box(x,2.4,1.4,1.0,l,C_CDBR); enc_c.append((x+0.7,2.4))
arrow(1.3,2.9,1.7,2.9); arrow(3.3,2.9,3.8,2.9)
for i in range(3):
    arrow(enc_x[i]+1.4,2.9,enc_x[i+1],2.9)
    ax.text(enc_x[i]+1.55,3.05,'down2×',fontsize=6.5,color='#6B7280')

# Decoder top row (right to left in value, laid left to right visually for clarity)
dec_x=[9.2,7.4,5.6,3.8]; dec_res=['H/8','H/4','H/2','H']
dec_c=[]
for x,r in zip(dec_x,dec_res):
    box(x,4.6,1.4,1.0,f'fuse+up\n{r}',C_SKIP); dec_c.append((x+0.7,4.6))
# encoder deepest -> first decoder
arrow(enc_c[-1][0],3.4,dec_c[0][0],4.6)
# decoder chain (right to left)
for i in range(3):
    arrow(dec_x[i],5.1,dec_x[i+1]+1.4,5.1)
# head after last decoder
box(11.0,4.6,1.6,1.0,'up 2× +\nHead 1×1\nlogits',C_HEAD)
arrow(dec_x[3]+1.4+0.0,5.1,11.0,5.1)  # from last decoder to head
# skip connections encoder->decoder (aligned by resolution)
# enc i (0..2, res H/2,H/4,H/8) -> dec j such that res match
for i,(ex,ey) in enumerate(enc_c[:3]):
    # matching decoder index: enc0 H/2 -> dec index2 (H/2), enc1 H/4->dec idx1, enc2 H/8->dec idx0
    j = 2 - i
    dx,dy = dec_c[j]
    arrow(ex, ey, dx, dy, dashed=True, color='#059669')

ax.text(6.5,1.2,'Encoder (Haar stem + CDBR)  →  Decoder (skip-fuse + upsample)  →  Head',
        ha='center', fontsize=10, style='italic')
ax.plot([], [], linestyle='--', color='#059669', label='skip connection')
ax.plot([], [], color='#333333', label='data flow')
ax.legend(loc='lower right', fontsize=8, frameon=False)

# CDBR inset
ax.add_patch(Rectangle((0.2,0.0),4.3,1.05,facecolor='#EFF6FF',edgecolor='#3B82F6',linewidth=1.1))
ax.text(2.35,0.92,'CDBR block',ha='center',fontsize=8.5,color='#1D4ED8',fontweight='bold')
box(0.4,0.3,0.8,0.4,'1×1\nreduce','#DBEAFE',fs=6.5)
box(1.45,0.55,0.85,0.32,'dir 1×5','#DBEAFE',fs=6.5)
box(1.45,0.18,0.85,0.32,'dir 5×1','#DBEAFE',fs=6.5)
box(1.45,-0.05,0.85,0.32,'dil3×3 d2','#DBEAFE',fs=6.5)
box(2.55,0.3,0.7,0.4,'cat\n1×1','#DBEAFE',fs=6.5)
box(3.5,0.3,0.7,0.4,'+ res','#DBEAFE',fs=6.5)
arrow(1.2,0.5,1.45,0.5); arrow(2.3,0.5,2.55,0.5); arrow(3.25,0.5,3.5,0.5)

fig.suptitle('LSFNet architecture (≈1.11 M parameters)', fontsize=13, y=0.99)
fig.tight_layout(rect=[0,0.0,1,0.96])
fig.savefig(f'{OUT}/fig_architecture.png', dpi=220, bbox_inches='tight')
print('saved corrected fig_architecture.png')
