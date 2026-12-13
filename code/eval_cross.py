"""Zero-shot cross-dataset evaluation (Plan A, step 3).

Loads a checkpoint produced by ``main.py`` (``*_best.pt``, containing the
Mean-Teacher weights) and evaluates it *directly* on another IRSTD benchmark
— NUDT-SIRST or IRSTD-1k — without any fine-tuning. This produces the
"train once, apply everywhere" evidence for the cross-dataset
generalisation claim.

Examples
--------
# SIRST-trained model -> NUDT-SIRST test set (zero-shot)
python eval_cross.py --ckpt ../results/ssl30_freq_best.pt \
    --img-dir ../data/NUDT-SIRST/test/images \
    --mask-dir ../data/NUDT-SIRST/test/masks \
    --out ../results/cross_nudt.json

# SIRST-trained model -> IRSTD-1k test set (zero-shot)
python eval_cross.py --ckpt ../results/ssl30_freq_best.pt \
    --img-dir ../data/IRSTD-1k/IRSTD1k_Img \
    --mask-dir ../data/IRSTD-1k/IRSTD1k_Label \
    --out ../results/cross_irstd1k.json

Mask conventions are auto-detected: ``{name}.png`` (NUDT-SIRST / IRSTD-1k)
or fused ``{name}_pixelsK.png`` (SIRST).
"""
import argparse
import json
import os

import torch

from dataset import CrossDataset
from metrics import compute_all
from model import LSFNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True,
                   help='checkpoint from main.py (uses teacher weights)')
    p.add_argument('--img-dir', required=True)
    p.add_argument('--mask-dir', required=True)
    p.add_argument('--names', default=None,
                   help='optional index txt; default = all images in img-dir')
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--thresh', type=float, default=0.5)
    p.add_argument('--limit', type=int, default=-1,
                   help='evaluate at most N images (-1 = all)')
    p.add_argument('--out', default=None)
    p.add_argument('--cpu', action='store_true', help='force CPU')
    return p.parse_args()


def main():
    a = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available()
                          and not a.cpu else 'cpu')
    names = None
    if a.names:
        from dataset import read_split
        names = read_split(a.names)
    ds = CrossDataset(a.img_dir, a.mask_dir, names=names, img_size=a.img_size)
    if a.limit > 0:
        ds.names = ds.names[:a.limit]

    model = LSFNet().to(device)
    ckpt = torch.load(a.ckpt, map_location=device)
    state = ckpt.get('teacher', ckpt.get('student', ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'[ckpt] {a.ckpt} -> teacher weights '
          f'(missing={len(missing)}, unexpected={len(unexpected)})',
          flush=True)
    model.eval()

    pred_masks, gt_masks = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            img_t, mask_t, _name = ds[i]
            x = img_t.unsqueeze(0).to(device)
            prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            pred_masks.append(prob > a.thresh)
            gt_masks.append(mask_t.numpy()[0] > 0.5)
            if (i + 1) % 200 == 0:
                print(f'  {i + 1}/{len(ds)}', flush=True)

    m = compute_all(pred_masks, gt_masks)
    result = dict(ckpt=a.ckpt, img_dir=a.img_dir, n_images=len(ds),
                  img_size=a.img_size, thresh=a.thresh,
                  iou=round(m['iou'], 4), f1=round(m['f1'], 4),
                  pd=round(m['pd'], 4), fa=m['fa'])
    print(json.dumps(result, indent=2), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'w') as f:
            json.dump(result, f, indent=2)
        print(f'-> {a.out}', flush=True)


if __name__ == '__main__':
    main()
