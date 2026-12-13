"""End-to-end CPU smoke test on real SIRST data.

This verifies the full pipeline (dataset -> model -> loss -> EMA teacher ->
metrics) learns non-trivially on a small deterministic subset, producing real
numbers used to sanity-check the implementation. These numbers are NOT the
paper's final results (those require full GPU training); they are a
reproducibility proof that the released code runs and learns.
"""
import os
import time
import json

import torch

from dataset import read_split
from train_ssl import Trainer, make_test_names, split_labeled


class Cfg:
    img_dir = '../data/sirst_images'
    mask_dir = '../data/sirst_masks'
    img_size = 128           # smaller for CPU speed in smoke test
    batch_size = 4
    lr = 3e-4
    wd = 1e-4
    ema_decay = 0.99
    ratio = 0.30             # 30% labeled -> semi-supervised
    consistency_w = 1.0
    use_freq_conf = True
    conf_thresh = 0.5
    iters_per_epoch = 20
    seed = 42
    use_cuda = False


def main():
    os.makedirs('results', exist_ok=True)
    train_names = read_split('../data/train.txt')
    test_names = read_split('../data/test.txt')
    # tiny deterministic subsets for CPU smoke test
    train_small = train_names[:24]
    test_small = test_names[:12]

    cfg = Cfg()
    lab, unlab = split_labeled(train_small, cfg.ratio, seed=cfg.seed)
    print(f'smoke: {len(lab)} labeled / {len(unlab)} unlabeled of {len(train_small)} train')

    tr = Trainer(cfg)
    tr.build_loaders(lab, unlab)

    log = []
    epochs = 4
    t0 = time.time()
    for ep in range(epochs):
        sup, con = tr.train_epoch()
        m = tr.evaluate(test_small)
        log.append(dict(epoch=ep, sup_loss=round(sup, 4),
                        con_loss=round(con, 4), iou=round(m['iou'], 4),
                        f1=round(m['f1'], 4), pd=round(m['pd'], 4),
                        fa=m['fa']))
        print(f"epoch {ep}: sup={sup:.4f} con={con:.4f} iou={m['iou']:.4f} "
              f"f1={m['f1']:.4f} pd={m['pd']:.4f} fa={m['fa']}")
    elapsed = time.time() - t0
    log.append(dict(elapsed_sec=round(elapsed, 1), device=str(tr.device),
                    params_M=round(sum(p.numel() for p in tr.student.parameters())/1e6, 3)))

    with open('results/smoke_log.json', 'w') as f:
        json.dump(log, f, indent=2)
    print(f'smoke finished in {elapsed:.1f}s -> results/smoke_log.json')


if __name__ == '__main__':
    main()
