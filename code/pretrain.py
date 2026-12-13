"""Self-supervised contrastive pretraining of the LSFNet encoder (Plan A).

Trains the LSFNet encoder on unlabeled infrared background imagery with a
SimCLR-style objective (NT-Xent over two augmented views), learning a generic
infrared feature representation *without any annotations*. The resulting
encoder weights initialise the downstream semi-/fully-supervised training
(``main.py --init-from``), which is the foundation of the paper's
"pretrain -> few-shot fine-tune -> cross-dataset transfer" protocol.

Typical usage (RTX 3060, ~2.7 k unlabelled infrared images pooled from
SIRST, NUDT-SIRST and IRSTD-1k):
    python pretrain.py --bg-dir ../data/background_pool \
        --epochs 100 --batch-size 64 --img-size 256 \
        --out ../results/pretrain_simclr.pt

A quick code check on a handful of images:
    python pretrain.py --bg-dir ../data/sirst_images --epochs 2 \
        --batch-size 8 --img-size 128 --out /tmp/pre.pt
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import BackgroundDataset
from model import LSFNet
from train_ssl import set_seed


class SimCLRModel(nn.Module):
    """LSFNet encoder + MLP projection head for contrastive pretraining."""

    def __init__(self, chs=(64, 96, 144, 216), proj_dim=128):
        super().__init__()
        self.net = LSFNet(chs=chs)
        feat_dim = chs[-1]
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim), nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim))

    def forward(self, x):
        feats = self.net.encoder(x)
        h = feats[-1].mean(dim=(2, 3))          # global average pooling
        return F.normalize(self.proj(h), dim=1)  # L2-normalised embedding


def nt_xent(z1, z2, tau=0.5):
    """NT-Xent loss between two batches of L2-normalised embeddings."""
    B = z1.size(0)
    z = torch.cat([z1, z2], dim=0)                      # (2B, D)
    sim = torch.mm(z, z.t()) / tau                      # (2B, 2B)
    sim.fill_diagonal_(float('-inf'))
    targets = torch.arange(B, device=z.device)
    targets = torch.cat([targets + B, targets])         # positives pairing
    return F.cross_entropy(sim, targets)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--bg-dir', required=True,
                   help='folder with unlabeled infrared background images')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--tau', type=float, default=0.5)
    p.add_argument('--proj-dim', type=int, default=128)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--out', default='../results/pretrain_simclr.pt')
    p.add_argument('--cpu', action='store_true', help='force CPU')
    return p.parse_args()


def main():
    a = parse_args()
    set_seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available()
                          and not a.cpu else 'cpu')
    ds = BackgroundDataset(a.bg_dir, img_size=a.img_size)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=True,
                        drop_last=True, num_workers=0, pin_memory=True)
    model = SimCLRModel(proj_dim=a.proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=a.epochs * len(loader))

    print(f'device={device}  images={len(ds)}  iters/epoch={len(loader)}',
          flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        tot, n = 0.0, 0
        for v1, v2 in loader:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)
            loss = nt_xent(model(v1), model(v2), tau=a.tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * v1.size(0)
            n += v1.size(0)
        print(f'ep{ep}: nt-xent={tot / max(n, 1):.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
        if (ep + 1) % a.save_every == 0 or ep == a.epochs - 1:
            torch.save({'encoder': model.net.encoder.state_dict(),
                        'epoch': ep, 'loss': tot / max(n, 1),
                        'img_size': a.img_size}, a.out)
    print(f'DONE -> {a.out} ({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
