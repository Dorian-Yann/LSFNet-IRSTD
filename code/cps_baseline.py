"""CPS baseline on LSFNet: two independent networks, cross pseudo supervision,
no EMA teacher — generic-SSL-framework comparison requested by reviewers.
Reuses the exact data pipeline of train_ssl.py (split_labeled, SIRSTDataset,
StrongAugment) and the same val-selected, one-shot-test protocol."""
import argparse, json, os, random
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader

from dataset import SIRSTDataset, StrongAugment, read_split, fuse_mask
from losses import frequency_confidence
from model import LSFNet
from metrics import compute_all
from train_ssl import seg_loss, split_labeled

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ratio', type=float, default=0.3)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--conf-thresh', type=float, default=0.5)
    p.add_argument('--consistency-w', type=float, default=1.0)
    p.add_argument('--freq-conf', action='store_true',
                   help='weight cross pseudo-labels by frequency confidence')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    img_dir, mask_dir = '../data/sirst_images', '../data/sirst_masks'
    train_names = read_split('../data/train.txt')
    names_labeled, names_unlabeled = split_labeled(train_names, a.ratio, seed=a.seed)
    val_names = read_split('../data/val.txt')
    test_names = read_split('../data/test.txt')

    labeled_ds = SIRSTDataset(img_dir, mask_dir, names_labeled,
                              img_size=a.img_size, augment=True, labeled=True)
    lab_loader = DataLoader(labeled_ds, batch_size=a.batch_size, shuffle=True,
                            drop_last=True, num_workers=0)

    m1, m2 = LSFNet().to(dev), LSFNet().to(dev)
    opt = torch.optim.AdamW(list(m1.parameters()) + list(m2.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    strong_aug = StrongAugment()
    rng = random.Random(a.seed)

    def evaluate(model, names):
        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for name in names:
                img = Image.open(os.path.join(img_dir, name + '.png')).convert('L')
                img = img.resize((a.img_size, a.img_size), Image.BILINEAR)
                x = TF.to_tensor(img).unsqueeze(0).to(dev)
                prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
                preds.append(prob > 0.5)
                gt = fuse_mask(mask_dir, name)
                gt = gt.resize((a.img_size, a.img_size), Image.NEAREST)
                gts.append(np.array(gt) > 127)
        return compute_all(preds, gts)

    best = {'val_iou': -1.0, 'epoch': -1}
    hist = []
    iters_per_epoch = max(1, len(names_unlabeled) // a.batch_size)
    for ep in range(a.epochs):
        m1.train(); m2.train()
        lab_iter = iter(lab_loader)
        for _ in range(iters_per_epoch):
            try:
                img_l, mask_l = next(lab_iter)
            except StopIteration:
                lab_iter = iter(lab_loader)
                img_l, mask_l = next(lab_iter)
            img_l, mask_l = img_l.to(dev), mask_l.to(dev)
            l_sup = seg_loss(m1(img_l), mask_l) + seg_loss(m2(img_l), mask_l)

            # unlabeled stream: weak view -> pseudo labels, strong view -> student
            unl = rng.sample(names_unlabeled, a.batch_size)
            weak_list = []
            for n in unl:
                img = Image.open(os.path.join(img_dir, n + '.png')).convert('L')
                img = img.resize((a.img_size, a.img_size), Image.BILINEAR)
                weak_list.append(TF.to_tensor(img))
            weak = torch.stack(weak_list).to(dev)
            with torch.no_grad():
                p1 = (torch.sigmoid(m1(weak)) > a.conf_thresh).float()
                p2 = (torch.sigmoid(m2(weak)) > a.conf_thresh).float()
            strong = torch.stack([strong_aug(w.cpu()).to(dev) for w in weak])
            if a.freq_conf:
                w2 = frequency_confidence(weak, p2)
                w1 = frequency_confidence(weak, p1)
                l_cps = ((torch.nn.functional.binary_cross_entropy_with_logits(
                    m1(strong), p2, reduction='none') * w2).mean() +
                         (torch.nn.functional.binary_cross_entropy_with_logits(
                    m2(strong), p1, reduction='none') * w1).mean())
            else:
                l_cps = (torch.nn.functional.binary_cross_entropy_with_logits(m1(strong), p2) +
                         torch.nn.functional.binary_cross_entropy_with_logits(m2(strong), p1))
            loss = l_sup + a.consistency_w * l_cps
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

        m = evaluate(m1, val_names)
        hist.append({'epoch': ep, 'val_iou': round(m['iou'], 4)})
        if m['iou'] > best['val_iou']:
            best = {'val_iou': round(m['iou'], 4), 'epoch': ep}
            torch.save({'model': m1.state_dict()}, a.out.replace('.json', '_best.pt'))
        if ep % 25 == 0:
            print(f"ep{ep} val_iou={m['iou']:.4f}")

    m1.load_state_dict(torch.load(a.out.replace('.json', '_best.pt'))['model'])
    res = evaluate(m1, test_names)
    out = {'method': 'CPS two-network cross pseudo supervision on LSFNet (no EMA teacher)',
           'config': vars(a), 'val_best': best,
           'test_final': {k: round(v, 4) for k, v in res.items()},
           'history': hist[::10]}
    json.dump(out, open(a.out, 'w'), indent=2)
    print('TEST (one-shot, val-selected ep%d):' % best['epoch'], out['test_final'])
    print('BEST val iou=%.4f -> %s' % (best['val_iou'], a.out))

if __name__ == '__main__':
    main()
