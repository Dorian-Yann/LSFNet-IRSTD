"""Dataset for infrared small target detection (IRSTD).

Supports the official SIRST (NUAA-SIRST v1) splits from YimianDai/sirst.
Masks may contain multiple instances per image (``*_pixels0.png``,
``*_pixels1.png`` ...); they are fused into a single binary mask.
"""
import os
import glob
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


def read_split(txt_path):
    """Read an official index file (one image basename per line)."""
    names = []
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                names.append(line)
    return names


def fuse_mask(mask_dir, name):
    """Fuse all instance masks ``{name}_pixelsK.png`` into one binary mask."""
    cands = sorted(glob.glob(os.path.join(mask_dir, name + '_pixels*.png')))
    if not cands:
        raise FileNotFoundError(f'no mask for {name}')
    base = None
    for p in cands:
        m = np.array(Image.open(p).convert('L'))
        if base is None:
            base = m
        else:
            base = np.maximum(base, m)
    return Image.fromarray((base > 0).astype(np.uint8) * 255)


class SIRSTDataset(Dataset):
    """Labeled subset of SIRST for (semi-)supervised training.

    Parameters
    ----------
    img_dir, mask_dir : str
        Directories with images (``{name}.png``) and masks.
    names : list of str
        Image basenames to include.
    img_size : int
        Square crop/resize size used for training.
    augment : bool
        Apply random flips/crop for training.
    labeled : bool
        Whether ground-truth masks are returned (False -> unlabeled stream).
    """

    def __init__(self, img_dir, mask_dir, names, img_size=256,
                 augment=False, labeled=True):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.names = list(names)
        self.img_size = img_size
        self.augment = augment
        self.labeled = labeled

    def __len__(self):
        return len(self.names)

    def _load(self, idx):
        name = self.names[idx]
        img = Image.open(os.path.join(self.img_dir, name + '.png')).convert('L')
        if self.labeled:
            mask = fuse_mask(self.mask_dir, name)
        else:
            mask = Image.new('L', img.size, 0)
        return img, mask

    def _random_resized_crop(self, img, mask):
        w, h = img.size
        scale = random.uniform(0.6, 1.0)
        tw = max(self.img_size, int(w * scale))
        th = max(self.img_size, int(h * scale))
        img = img.resize((tw, th), Image.BILINEAR)
        mask = mask.resize((tw, th), Image.NEAREST)
        if tw == self.img_size and th == self.img_size:
            return img, mask
        left = random.randint(0, tw - self.img_size)
        top = random.randint(0, th - self.img_size)
        img = TF.crop(img, top, left, self.img_size, self.img_size)
        mask = TF.crop(mask, top, left, self.img_size, self.img_size)
        return img, mask

    def __getitem__(self, idx):
        img, mask = self._load(idx)
        if self.augment:
            img, mask = self._random_resized_crop(img, mask)
            if random.random() < 0.5:
                img = TF.hflip(img); mask = TF.hflip(mask)
            if random.random() < 0.5:
                img = TF.vflip(img); mask = TF.vflip(mask)
        else:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        img_t = TF.to_tensor(img).float()
        mask_np = np.array(mask)
        mask_t = torch.from_numpy((mask_np > 127).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t


IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


class BackgroundDataset(Dataset):
    """Unlabeled infrared image pool for self-supervised pretraining.

    Scans a directory (recursively) for images and returns two independent
    augmented views of the same image, as required by contrastive
    (SimCLR-style) pretraining. No masks are involved, so any collection of
    infrared background imagery can be used (e.g. the ~43.5 k background
    images shipped with the NUDT-SIRST repository).

    Parameters
    ----------
    root : str
        Directory containing unlabeled infrared images (searched recursively).
    img_size : int
        Square crop size of the returned views.
    """

    def __init__(self, root, img_size=256):
        self.root = root
        self.img_size = img_size
        self.paths = []
        for dirpath, _dirs, files in os.walk(root):
            for fn in sorted(files):
                if fn.lower().endswith(IMG_EXTS):
                    self.paths.append(os.path.join(dirpath, fn))
        if not self.paths:
            raise FileNotFoundError(f'no images found under {root}')
        self.photo = StrongAugment(noise_std=0.05)

    def __len__(self):
        return len(self.paths)

    def _view(self, img):
        w, h = img.size
        scale = random.uniform(0.4, 1.0)
        tw = max(self.img_size, int(w * scale))
        th = max(self.img_size, int(h * scale))
        img = img.resize((tw, th), Image.BILINEAR)
        left = random.randint(0, tw - self.img_size)
        top = random.randint(0, th - self.img_size)
        img = TF.crop(img, top, left, self.img_size, self.img_size)
        if random.random() < 0.5:
            img = TF.hflip(img)
        if random.random() < 0.5:
            img = TF.vflip(img)
        t = TF.to_tensor(img).float()
        return self.photo(t)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('L')
        return self._view(img), self._view(img)


class CrossDataset(Dataset):
    """Generic evaluation dataset for cross-dataset generalisation tests.

    Handles the two mask conventions used by the public IRSTD benchmarks:

    * SIRST: one or more instance masks ``{name}_pixelsK.png`` (fused);
    * NUDT-SIRST / IRSTD-1k: a single mask ``{name}.png`` per image.

    Returns (image_tensor, mask_tensor, name); images are resized to
    ``img_size`` for evaluation.
    """

    def __init__(self, img_dir, mask_dir, names=None, img_size=256):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        if names is None:
            names = []
            for fn in sorted(os.listdir(img_dir)):
                if fn.lower().endswith(IMG_EXTS):
                    names.append(os.path.splitext(fn)[0])
        self.names = list(names)

    def __len__(self):
        return len(self.names)

    def _load_mask(self, name):
        cands = sorted(glob.glob(os.path.join(self.mask_dir,
                                              name + '_pixels*.png')))
        if cands:
            base = None
            for p in cands:
                m = np.array(Image.open(p).convert('L'))
                base = m if base is None else np.maximum(base, m)
            return Image.fromarray((base > 0).astype(np.uint8) * 255)
        for ext in IMG_EXTS:
            p = os.path.join(self.mask_dir, name + ext)
            if os.path.exists(p):
                return Image.open(p).convert('L')
        raise FileNotFoundError(f'no mask for {name} in {self.mask_dir}')

    def _find_image(self, name):
        for ext in IMG_EXTS:
            p = os.path.join(self.img_dir, name + ext)
            if os.path.exists(p):
                return Image.open(p).convert('L')
        raise FileNotFoundError(f'no image for {name} in {self.img_dir}')

    def __getitem__(self, idx):
        name = self.names[idx]
        img = self._find_image(name).resize((self.img_size, self.img_size),
                                            Image.BILINEAR)
        mask = self._load_mask(name).resize((self.img_size, self.img_size),
                                            Image.NEAREST)
        img_t = TF.to_tensor(img).float()
        mask_t = torch.from_numpy(
            (np.array(mask) > 127).astype(np.float32)).unsqueeze(0)
        return img_t, mask_t, name


class StrongAugment:
    """Photometric + geometric strong augmentation for the student stream.

    Applied on top of the geometric transform shared with the teacher view so
    that the teacher sees a weakly-augmented input while the student receives a
    harder one (standard consistency-regularisation protocol).
    """

    def __init__(self, noise_std=0.05, gamma=(0.7, 1.4), bright=(0.7, 1.3)):
        self.noise_std = noise_std
        self.gamma = gamma
        self.bright = bright

    def __call__(self, img_t):
        # img_t: (1,H,W) in [0,1]
        g = random.uniform(*self.gamma)
        img_t = img_t.clamp(0, 1) ** g
        b = random.uniform(*self.bright)
        img_t = img_t * b
        if random.random() < 0.9:
            noise = torch.randn_like(img_t) * self.noise_std
            img_t = img_t + noise
        return img_t.clamp(0.0, 1.0)
