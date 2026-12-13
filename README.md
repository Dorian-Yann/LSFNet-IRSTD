# Reproduction Package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25158202.svg)](https://doi.org/10.5281/zenodo.25158202)

**Self-Supervised Pretraining and Frequency-Guided Semi-Supervised Learning on a
Lightweight Network for Infrared Small Target Detection**

Every number in the paper can be reproduced or verified with this package.
Contents:

```
repro_pack/
├── README.md                ← this file
├── requirements.txt
├── verify_numbers.py        ← recompute every table value from the logs
├── code/                    ← all training / evaluation scripts
├── data/
│   ├── splits/              ← SIRST train/val/test split files (ours)
│   └── pool_manifest.json   ← machine-readable pretraining-pool manifest
├── results/
│   ├── v2/                  ← reference logs (sup100 / SSL50 / SSL10)
│   └── v3/                  ← all 51 logs used in the paper
└── checkpoints/             ← key weights for direct evaluation
```

## 1. Environment

- Python 3.10+ (developed on 3.14), PyTorch 2.x with CUDA (developed on
  2.14.1+cu126), a single consumer GPU (developed on RTX 3060 Laptop, 6 GB);
  CPU-only also works (much slower).

```bash
pip install -r requirements.txt
```

## 2. Datasets

The three public benchmarks are not redistributed; download them from their
official releases and arrange as follows:

```
data/
├── sirst_images/  sirst_masks/          ← SIRST (a.k.a. NUAA-SIRST v1)
├── irstd1k_images/ irstd1k_masks/       ← IRSTD-1k (plus its official split file)
└── nudt_images/   nudt_masks/           ← NUDT-SIRST (all 1327 images)
```

The SIRST split files we used are included in `data/splits/`
(`train.txt` 256 / `val.txt` 85 / `test.txt` 86).

**Leakage-free pretraining pools** are defined by `data/pool_manifest.json`
(256 / 1056 / 2383 images, all training-side; the manifest lists every file).
To verify the audit yourself:

```bash
python code/check_pool_leakage.py   # prints empty intersections or exits non-zero
```

## 3. Reproduce the experiments (in paper order)

### 3.1 Deployment benchmark (Table in Sec. Efficiency)

```bash
python code/benchmark.py        # ~1 min; writes benchmark JSON
```

### 3.2 Main semi-supervised ablation (Table 1, 30% labels, 400 epochs)

```bash
# proposed combination, five seeds
for s in 42 43 44 45 46; do
  python code/main.py --ratio 0.30 --combo-conf --epochs 400 \
    --batch-size 8 --img-size 256 --seed $s --out results/v3/ssl30_combo_s$s.json
done
# ablation variants (replace --combo-conf):
#   plain:      (no flag)
#   frequency:  --freq-conf
#   certainty:  --entropy-conf
```

Expected: combo 0.596 ± 0.019 > certainty 0.587 > plain 0.574 > freq 0.569.

### 3.3 CPS generic baseline (Table 1, last rows)

```bash
for s in 42 43 44; do python code/cps_baseline.py --ratio 0.30 --epochs 400 \
  --batch-size 8 --img-size 256 --seed $s --out results/v3/cps_s$s.json; done
python code/cps_baseline.py --ratio 0.30 --freq-conf --epochs 400 \
  --batch-size 8 --img-size 256 --seed 42 --out results/v3/cps_freq_s42.json
```

Expected: CPS 0.619 ± 0.008; CPS+freq 0.625 with val-best near epoch 95.

### 3.4 Training-budget analysis (800 epochs)

```bash
python code/main.py --ratio 0.30 --entropy-conf --epochs 800 \
  --batch-size 8 --img-size 256 --seed 43 --out results/v3/ssl30_entropy_s43_long.json
# (analogously for --combo-conf, seeds 42/43/44)
```

Expected: certainty 0.619 ± 0.006 vs combo 0.611 ± 0.005 at convergence.

### 3.5 Few-shot pretraining (Table 3)

```bash
# 1) pretrain on the leakage-free 2383-image pool (~2 h on RTX 3060)
python code/pretrain.py --bg-dir data/pool_clean_2983 --epochs 100 \
  --batch-size 64 --img-size 256 --out results/v3/pretrain_c2983.pt
# 2) fine-tune at 10% labels
for s in 42 43 44; do
  python code/main.py --ratio 0.10 --freq-conf \
    --init-from results/v3/pretrain_c2983.pt --epochs 400 \
    --batch-size 8 --img-size 256 --seed $s --out results/v3/fewshot10_c2983_s$s.json
done
```

Expected: 0.219 ± 0.069 vs from-scratch 0.066 ± 0.046 (wins all three seeds).

### 3.6 Zero-shot cross-dataset evaluation (Table 4)

```bash
python code/eval_cross.py --ckpt results/v3/ssl30_combo_s43_best.pt \
  --img-dir data/nudt_images --mask-dir data/nudt_masks \
  --img-size 256 --out results/v3/cross_nudt_combo_s43.json
python code/eval_cross.py --ckpt results/v3/ssl30_combo_s43_best.pt \
  --img-dir data/irstd1k_images --mask-dir data/irstd1k_masks \
  --img-size 512 --out results/v3/cross_irstd1k_combo_s43.json
```

Expected: NUDT IoU 0.325 / Pd 0.671; IRSTD-1k IoU 0.336 / Pd 0.824.

### 3.7 Sensitivity sweep (Sec. Robustness)

```bash
python code/main.py --ratio 0.30 --combo-conf --consistency-w 0.5 ...  # λ=0.5
python code/main.py --ratio 0.30 --combo-conf --conf-thresh 0.3 ...    # τ=0.3
python code/main.py --ratio 0.30 --combo-conf --additive-conf ...      # additive
```

Expected: all variants below the default configuration (0.585, seed 42).

## 4. Verify the paper's numbers without retraining

```bash
python verify_numbers.py
```

This recomputes every headline statistic (means, stds, paired deltas,
retention ratio, scaling points, sensitivity values) from the bundled JSON
logs and prints PASS/FAIL against the values printed in the paper.

## 5. Evaluate a released checkpoint directly

```bash
python code/eval_cross.py --ckpt checkpoints/ssl30_combo_s43_best.pt \
  --img-dir data/nudt_images --mask-dir data/nudt_masks --img-size 256
```

## 6. Notes

- GPU runs are not bit-exact across sessions (CUDA non-determinism); expect
  deviations within ±0.01 IoU. The bundled logs are the canonical record.
- The on-disk pool directory is historically named `c2983`; the verified file
  count is 2383 (see the manifest).
- License: code MIT; datasets remain under their original licenses.
