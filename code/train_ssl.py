"""Semi-supervised training engine for IRSTD.

Implements a Mean-Teacher consistency framework with the proposed
frequency-guided pseudo-label confidence weighting. Supports the three
experimental settings used in the paper:

* fully supervised (100% labels)          -> backbone baseline;
* semi-supervised at 10/30/50% labels     -> the proposed setting;
* ablations (no frequency confidence,
  plain consistency, no augmentation).    -> component study.

All experiments are reproducible via fixed random seeds and logged to CSV/JSON.
"""
import os
import time
import json
import random
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import SIRSTDataset, StrongAugment
from model import LSFNet, count_params
from losses import seg_loss, frequency_confidence, consistency_loss
from metrics import compute_all


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AverageMeter:
    def __init__(self):
        self.sum = 0.0
        self.n = 0

    def update(self, v, n=1):
        self.sum += v * n
        self.n += n

    @property
    def avg(self):
        return self.sum / max(self.n, 1)


def split_labeled(names, ratio, seed=42):
    """Deterministically split the train names into labeled/unlabeled pools."""
    rng = random.Random(seed)
    shuffled = list(names)
    rng.shuffle(shuffled)
    n_lab = max(1, int(round(len(shuffled) * ratio)))
    return shuffled[:n_lab], shuffled[n_lab:]


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device('cuda' if torch.cuda.is_available()
                                   and cfg.use_cuda else 'cpu')
        set_seed(cfg.seed)

        self.img_dir = cfg.img_dir
        self.mask_dir = cfg.mask_dir

        # build student & teacher
        self.student = LSFNet().to(self.device)
        self.teacher = LSFNet().to(self.device)
        # optional: initialise the encoder from self-supervised pretraining
        init_from = getattr(cfg, 'init_from', None)
        if init_from:
            ckpt = torch.load(init_from, map_location=self.device)
            enc = ckpt.get('encoder', ckpt)
            missing, unexpected = self.student.encoder.load_state_dict(
                enc, strict=False)
            print(f'[init-from] {init_from} (missing={len(missing)}, '
                  f'unexpected={len(unexpected)})', flush=True)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.ema_decay = cfg.ema_decay

        self.opt = torch.optim.AdamW(self.student.parameters(),
                                     lr=cfg.lr, weight_decay=cfg.wd)
        self.strong_aug = StrongAugment()
        self.best_iou = 0.0

    def _ema_update(self):
        d = self.ema_decay
        for tp, sp in zip(self.teacher.parameters(), self.student.parameters()):
            tp.data.mul_(d).add_(sp.data, alpha=1 - d)
        for tb, sb in zip(self.teacher.buffers(), self.student.buffers()):
            tb.data.copy_(sb.data)

    def build_loaders(self, names_labeled, names_unlabeled):
        labeled_ds = SIRSTDataset(self.img_dir, self.mask_dir, names_labeled,
                                  img_size=self.cfg.img_size, augment=True,
                                  labeled=True)
        self.labeled_loader = DataLoader(
            labeled_ds, batch_size=self.cfg.batch_size, shuffle=True,
            drop_last=True, num_workers=0)
        self.unlabeled_names = names_unlabeled
        return labeled_ds

    def train_epoch(self):
        self.student.train()
        self.teacher.train()
        sup_meter = AverageMeter()
        con_meter = AverageMeter()
        lab_iter = iter(self.labeled_loader)

        cfg = self.cfg
        for _ in range(cfg.iters_per_epoch):
            # ---- labeled stream (supervised) ----
            try:
                img_l, mask_l = next(lab_iter)
            except StopIteration:
                lab_iter = iter(self.labeled_loader)
                img_l, mask_l = next(lab_iter)
            img_l = img_l.to(self.device)
            mask_l = mask_l.to(self.device)
            logits = self.student(img_l)
            sup_loss = seg_loss(logits, mask_l)
            sup_meter.update(sup_loss.item(), img_l.size(0))

            # ---- unlabeled stream (consistency) ----
            con_loss = torch.tensor(0.0, device=self.device)
            if cfg.ratio < 1.0 and len(self.unlabeled_names) > 0 and \
               cfg.consistency_w > 0:
                names_batch = random.sample(self.unlabeled_names,
                                            min(len(self.unlabeled_names),
                                                cfg.batch_size))
                weak_imgs, weak_masks = [], []
                for name in names_batch:
                    img = Image.open(os.path.join(self.img_dir, name + '.png')).convert('L')
                    img = img.resize((cfg.img_size, cfg.img_size), Image.BILINEAR)
                    import torchvision.transforms.functional as TF
                    weak_imgs.append(TF.to_tensor(img))
                weak = torch.stack(weak_imgs).to(self.device)

                with torch.no_grad():
                    t_logits = self.teacher(weak)
                    t_probs = torch.sigmoid(t_logits)
                    pseudo_bin = (t_probs > cfg.conf_thresh).float()
                    if cfg.use_freq_conf:
                        conf = frequency_confidence(weak, pseudo_bin)
                    elif getattr(cfg, 'use_combo_conf', False):
                        # complementary combination: input-side frequency
                        # support x model-side probability certainty
                        freq_c = frequency_confidence(weak, pseudo_bin)
                        ent_c = (t_probs - 0.5).abs() * 2.0
                        conf = freq_c * ent_c
                    elif getattr(cfg, 'use_additive_conf', False):
                        # ablation: additive instead of multiplicative fusion
                        freq_c = frequency_confidence(weak, pseudo_bin)
                        ent_c = (t_probs - 0.5).abs() * 2.0
                        conf = 0.5 * (freq_c + ent_c)
                    elif getattr(cfg, 'use_entropy_conf', False):
                        # per-pixel certainty of the teacher probability
                        # (standard confidence weighting baseline): certainty
                        # is |p - 0.5| * 2, i.e. 1 at the extremes, 0 at the
                        # decision boundary. Uses no frequency information.
                        conf = (t_probs - 0.5).abs() * 2.0
                    else:
                        conf = torch.ones_like(pseudo_bin)

                strong = torch.stack([self.strong_aug(w.cpu()).to(self.device)
                                      for w in weak])
                s_logits = self.student(strong)
                con_loss = consistency_loss(s_logits, pseudo_bin, conf)
                con_meter.update(con_loss.item(), strong.size(0))

            loss = sup_loss + cfg.consistency_w * con_loss
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            self._ema_update()

        return sup_meter.avg, con_meter.avg

    @torch.no_grad()
    def evaluate(self, names, thresh=0.5):
        self.teacher.eval()
        pred_masks, gt_masks = [], []
        for name in names:
            img = Image.open(os.path.join(self.img_dir, name + '.png')).convert('L')
            img = img.resize((self.cfg.img_size, self.cfg.img_size), Image.BILINEAR)
            import torchvision.transforms.functional as TF
            x = TF.to_tensor(img).unsqueeze(0).to(self.device)
            logits = self.teacher(x)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            pred_masks.append(prob > thresh)
            from dataset import fuse_mask
            gt = fuse_mask(self.mask_dir, name)
            gt = gt.resize((self.cfg.img_size, self.cfg.img_size), Image.NEAREST)
            gt_masks.append(np.array(gt) > 127)
        return compute_all(pred_masks, gt_masks)


def make_test_names(img_dir, mask_dir, all_names, n):
    """Deterministic tiny subset for CPU smoke tests."""
    rng = random.Random(123)
    pool = [n for n in all_names]
    rng.shuffle(pool)
    return pool[:n]
