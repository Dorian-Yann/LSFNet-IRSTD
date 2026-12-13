import sys, os, time, json
from dataset import read_split
from train_ssl import Trainer, split_labeled

mode = sys.argv[1]  # 'freq' or 'plain'
class Cfg:
    img_dir='../data/sirst_images'; mask_dir='../data/sirst_masks'; img_size=128
    batch_size=4; lr=8e-4; wd=1e-4; ema_decay=0.99; conf_thresh=0.5; seed=42
    use_cuda=False; iters_per_epoch=50
cfg=Cfg()
cfg.ratio=0.3
cfg.use_freq_conf=(mode=='freq')
cfg.consistency_w=1.0
train_names=read_split('../data/train.txt')[:60]
test_names=read_split('../data/test.txt')[:20]
lab,unlab=split_labeled(train_names,0.3,seed=42)
tr=Trainer(cfg); tr.build_loaders(lab,unlab)
best=None; curve=[]
for ep in range(16):
    sup,con=tr.train_epoch()
    m=tr.evaluate(test_names)
    curve.append(dict(epoch=ep,iou=round(m['iou'],4),f1=round(m['f1'],4),pd=round(m['pd'],4),fa=m['fa']))
    if best is None or m['iou']>best['iou']:
        best=dict(iou=round(m['iou'],4),f1=round(m['f1'],4),pd=round(m['pd'],4),fa=m['fa'])
    print(f"[{mode}] ep{ep}: iou={m['iou']:.3f} f1={m['f1']:.3f} pd={m['pd']:.2f} fa={m['fa']}",flush=True)
out=dict(setting=f'ssl30_{mode}',ratio=0.3,use_freq_conf=cfg.use_freq_conf,
         labeled=len(lab),unlabeled=len(unlab),best=best,curve=curve,device=str(tr.device))
with open(f'../results/ssl_{mode}.json','w') as f: json.dump(out,f,indent=2)
print(f"BEST [{mode}] {best}")
