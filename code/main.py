"""Main GPU training entry point for reproducing the paper's full results.

Run this on your RTX 3060 (or better) to produce the final numbers reported
in the manuscript. It trains the proposed method and all baselines/ablations
on the full SIRST dataset at the paper's resolution, logging IoU/F1/Pd/Fa per
epoch and saving the best checkpoint.

Example (30% labeled, proposed frequency-confidence consistency):
    python main.py --ratio 0.30 --freq-conf --img-size 256 --epochs 400 \
        --batch-size 8 --out results/ssl30_freq.json

Baselines / ablations:
    # fully supervised backbone (100% labels)
    python main.py --ratio 1.0 --img-size 256 --epochs 400 --out results/sup100.json
    # semi-supervised 30%, plain consistency (no frequency weighting)
    python main.py --ratio 0.30 --img-size 256 --epochs 400 --out results/ssl30_plain.json
    # 10% and 50% label ratios
    python main.py --ratio 0.10 --freq-conf --out results/ssl10_freq.json
    python main.py --ratio 0.50 --freq-conf --out results/ssl50_freq.json
"""
import argparse
import os
import time
import json

import torch

from dataset import read_split
from train_ssl import Trainer, split_labeled


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--img-dir', default='../data/sirst_images')
    p.add_argument('--mask-dir', default='../data/sirst_masks')
    p.add_argument('--train-split', default='../data/train.txt',
                   help='training pool index file (val images are excluded; '
                        'train.txt = trainval.txt minus val.txt)')
    p.add_argument('--val-split', default='../data/val.txt',
                   help='validation index file used for model selection '
                        '(checkpoint is chosen by val IoU, never by test)')
    p.add_argument('--test-split', default='../data/test.txt',
                   help='test index file, evaluated once at the end with the '
                        'val-selected checkpoint')
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--iters-per-epoch', type=int, default=-1,
                   help='-1 = one full pass over labeled set')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--ratio', type=float, default=0.30)
    p.add_argument('--init-from', default=None,
                   help='pretrained encoder checkpoint from pretrain.py '
                        '(few-shot / fine-tuning experiments)')
    p.add_argument('--freq-conf', action='store_true')
    p.add_argument('--entropy-conf', action='store_true',
                   help='ablation: teacher-probability certainty weighting '
                        '(no frequency information)')
    p.add_argument('--combo-conf', action='store_true',
                   help='frequency x entropy complementary weighting')
    p.add_argument('--additive-conf', action='store_true',
                   help='ablation: additive (freq+entropy)/2 weighting')
    p.add_argument('--consistency-w', type=float, default=1.0)
    p.add_argument('--conf-thresh', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--out', default='results/run.json')
    p.add_argument('--cpu', action='store_true', help='force CPU')
    return p.parse_args()


def main():
    a = parse_args()

    class Cfg:
        pass
    cfg = Cfg()
    cfg.img_dir = a.img_dir
    cfg.mask_dir = a.mask_dir
    cfg.img_size = a.img_size
    cfg.batch_size = a.batch_size
    cfg.lr = a.lr
    cfg.wd = a.wd
    cfg.ema_decay = a.ema_decay
    cfg.ratio = a.ratio
    cfg.init_from = a.init_from
    cfg.use_freq_conf = a.freq_conf
    cfg.use_entropy_conf = a.entropy_conf
    cfg.use_combo_conf = a.combo_conf
    cfg.use_additive_conf = a.additive_conf
    cfg.consistency_w = a.consistency_w
    cfg.conf_thresh = a.conf_thresh
    cfg.seed = a.seed
    cfg.use_cuda = not a.cpu

    train_names = read_split(a.train_split)
    val_names = read_split(a.val_split)
    test_names = read_split(a.test_split)
    lab, unlab = split_labeled(train_names, a.ratio, seed=a.seed)

    # iters per epoch
    if a.iters_per_epoch <= 0:
        cfg.iters_per_epoch = max(1, len(lab) // a.batch_size)
    else:
        cfg.iters_per_epoch = a.iters_per_epoch

    tr = Trainer(cfg)
    tr.build_loaders(lab, unlab)

    def brief(m):
        return dict(iou=round(m['iou'], 4), miou=round(m['miou'], 4),
                    f1=round(m['f1'], 4), pd=round(m['pd'], 4), fa=m['fa'],
                    fa_pix=round(m['fa_pix_rate'] * 1e6, 2))

    history = []
    best_iou = -1.0
    best_metrics = None
    ckpt_path = a.out.replace('.json', '_best.pt')
    t0 = time.time()
    for ep in range(a.epochs):
        sup, con = tr.train_epoch()
        if ep % a.eval_every == 0 or ep == a.epochs - 1:
            m = tr.evaluate(val_names)   # model selection on VALIDATION only
            rec = dict(epoch=ep, sup_loss=round(sup, 4),
                       con_loss=round(con, 4), **brief(m))
            history.append(rec)
            print(f"ep{ep}: sup={sup:.3f} con={con:.3f} iou={m['iou']:.3f} "
                  f"f1={m['f1']:.3f} pd={m['pd']:.2f} fa={m['fa']} (val)",
                  flush=True)
            if m['iou'] > best_iou:
                best_iou = m['iou']
                best_metrics = dict(rec)
                torch.save({'student': tr.student.state_dict(),
                            'teacher': tr.teacher.state_dict(),
                            'epoch': ep, 'val_metrics': best_metrics},
                           ckpt_path)
        else:
            print(f"ep{ep}: sup={sup:.3f} con={con:.3f}", flush=True)

    # final one-shot TEST evaluation with the val-selected checkpoint
    ckpt = torch.load(ckpt_path, map_location=tr.device)
    tr.student.load_state_dict(ckpt['student'])
    tr.teacher.load_state_dict(ckpt['teacher'])
    m_test = tr.evaluate(test_names)
    test_final = brief(m_test)
    print(f"\nTEST (one-shot, val-selected ep{ckpt['epoch']}): "
          f"iou={m_test['iou']:.4f} miou={m_test['miou']:.4f} "
          f"f1={m_test['f1']:.4f} pd={m_test['pd']:.4f} "
          f"fa={m_test['fa']} fa_pix={test_final['fa_pix']}", flush=True)

    result = dict(
        config=dict(ratio=a.ratio, freq_conf=a.freq_conf,
                    entropy_conf=a.entropy_conf, combo_conf=a.combo_conf, additive_conf=a.additive_conf, img_size=a.img_size,
                    batch_size=a.batch_size, epochs=a.epochs, lr=a.lr,
                    ema_decay=a.ema_decay, seed=a.seed,
                    init_from=a.init_from),
        protocol='checkpoint selected by val IoU; test evaluated once',
        labeled=len(lab), unlabeled=len(unlab),
        n_val=len(val_names), n_test=len(test_names),
        device=str(tr.device),
        params_M=round(sum(p.numel() for p in tr.student.parameters())/1e6, 3),
        val_best=best_metrics, test_final=test_final, history=history,
        total_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"BEST val iou={best_iou:.4f} -> {a.out}")


if __name__ == '__main__':
    main()
