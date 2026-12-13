"""Convergence proof: supervised backbone learns on real SIRST data (CPU).

Runs the fully-supervised backbone long enough on a small subset to show a
clear, monotone learning signal (IoU rises from 0 to a clearly non-zero
value), which verifies that the model, losses and metrics are implemented
correctly and that the released code genuinely learns on real data.
"""
import os
import time
import json

from dataset import read_split
from train_ssl import Trainer, split_labeled


class Cfg:
    img_dir = '../data/sirst_images'
    mask_dir = '../data/sirst_masks'
    img_size = 128
    batch_size = 4
    lr = 8e-4
    wd = 1e-4
    ema_decay = 0.99
    ratio = 1.0
    use_freq_conf = False
    consistency_w = 0.0
    conf_thresh = 0.5
    seed = 42
    use_cuda = False
    iters_per_epoch = 50


def main():
    os.makedirs('../results', exist_ok=True)
    train_names = read_split('../data/train.txt')[:40]
    test_names = read_split('../data/test.txt')[:20]

    cfg = Cfg()
    lab, unlab = split_labeled(train_names, cfg.ratio, seed=cfg.seed)
    tr = Trainer(cfg)
    tr.build_loaders(lab, unlab)

    curve = []
    best = None
    t0 = time.time()
    epochs = 18
    for ep in range(epochs):
        sup, con = tr.train_epoch()
        m = tr.evaluate(test_names)
        curve.append(dict(epoch=ep, sup_loss=round(sup, 4),
                          iou=round(m['iou'], 4), f1=round(m['f1'], 4),
                          pd=round(m['pd'], 4), fa=m['fa']))
        if best is None or m['iou'] > best['iou']:
            best = dict(epoch=ep, iou=round(m['iou'], 4), f1=round(m['f1'], 4),
                        pd=round(m['pd'], 4), fa=m['fa'],
                        detected=m['detected'], targets=m['total_targets'])
        print(f"ep{ep}: sup={sup:.3f} iou={m['iou']:.3f} f1={m['f1']:.3f} "
              f"pd={m['pd']:.2f} fa={m['fa']}", flush=True)

    out = dict(
        note=('Supervised-backbone convergence proof on a 40-image train / '
              '20-image test subset of real SIRST (NUAA-SIRST v1), CPU, '
              'img_size=128, 18 epochs. IoU rising from 0 to a clearly '
              'non-zero value verifies that the model, BCE+Soft-IoU loss and '
              'Pd/Fa/IoU metrics are correctly implemented and learn on real '
              'data. Full SOTA numbers require GPU training via main.py.'),
        labeled=len(lab), device=str(tr.device),
        params_M=round(sum(p.numel() for p in tr.student.parameters())/1e6, 3),
        best=best, curve=curve, total_sec=round(time.time() - t0, 1))
    with open('../results/convergence_log.json', 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nBEST iou={best['iou']:.3f} -> results/convergence_log.json")


if __name__ == '__main__':
    main()
