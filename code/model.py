"""Lightweight backbone for infrared small target detection (IRSTD).

The network follows the encoder-decoder design used by recent efficient IRSTD
models, with two distinctive components motivated by the target's physics:

* CDBR (Channel-split Directional Bottleneck Residual) blocks: a grouped
  directional convolution branch captures the anisotropic blob structure of
  small targets while keeping the parameter count low.
* A Haar frequency-decoupled stem: the first downsample explicitly separates
  the high-frequency (detail) sub-band, where small targets concentrate their
  energy, from the low-frequency background, an inductive bias that eases
  learning under limited annotations.

The whole model stays below 1.5 M parameters so that it can be trained on a
consumer GPU (e.g. RTX 3060 laptop) or CPU, which is central to the
resource-constrained narrative of this work.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1, p=1, groups=1, dilation=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, s, p, groups=groups, bias=False,
                      dilation=dilation),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True))


class CDBRBlock(nn.Module):
    """Channel-split Directional Bottleneck Residual block."""

    def __init__(self, ch, bottleneck=None, dilation=2):
        super().__init__()
        bottleneck = bottleneck or ch // 4
        self.reduce = ConvBN(ch, bottleneck, 1, 1, 0)
        # directional anisotropic convs (grouped for efficiency); pad keeps size
        self.dir_h = ConvBN(bottleneck, bottleneck, (1, 5), 1, (0, 2), groups=bottleneck)
        self.dir_v = ConvBN(bottleneck, bottleneck, (5, 1), 1, (2, 0), groups=bottleneck)
        self.context = ConvBN(bottleneck, bottleneck, 3, 1, dilation,
                              groups=bottleneck, dilation=dilation)
        self.expand = ConvBN(bottleneck * 3, ch, 1, 1, 0)

    def forward(self, x):
        b = self.reduce(x)
        feats = [self.dir_h(b), self.dir_v(b), self.context(b)]
        out = self.expand(torch.cat(feats, dim=1))
        return F.relu(x + out, inplace=True)


def haar_decompose(x):
    """Split input into (low, high_h, high_v, high_d) sub-bands via Haar wavelet.

    Input: (B,C,H,W). Returns (B,4C,H/2,W/2).
    """
    B, C, H, W = x.shape
    x = x.view(B, C, H // 2, 2, W // 2, 2)
    # even/odd rows and cols
    ll = (x[..., 0, :, 0] + x[..., 0, :, 1] + x[..., 1, :, 0] + x[..., 1, :, 1])
    lh = (x[..., 0, :, 0] + x[..., 0, :, 1] - x[..., 1, :, 0] - x[..., 1, :, 1])
    hl = (x[..., 0, :, 0] - x[..., 0, :, 1] + x[..., 1, :, 0] - x[..., 1, :, 1])
    hh = (x[..., 0, :, 0] - x[..., 0, :, 1] - x[..., 1, :, 0] + x[..., 1, :, 1])
    out = torch.stack([ll, lh, hl, hh], dim=1)  # B,4,C,H/2,W/2
    return out.view(B, 4 * C, H // 2, W // 2) * 0.5


class HaarStem(nn.Module):
    """First stage: Haar frequency-decoupled downsampling stem."""

    def __init__(self, cin, cout):
        super().__init__()
        self.fuse = ConvBN(cin * 4, cout, 3, 1, 1)

    def forward(self, x):
        return self.fuse(haar_decompose(x))


class Encoder(nn.Module):
    def __init__(self, cin, chs):
        super().__init__()
        self.stem = HaarStem(cin, chs[0])
        self.blocks = nn.ModuleList([CDBRBlock(c) for c in chs])
        self.downs = nn.ModuleList(
            [ConvBN(chs[i], chs[i + 1], 2, 2, 0) for i in range(len(chs) - 1)])

    def forward(self, x):
        feats = []
        out = self.stem(x)
        out = self.blocks[0](out)
        feats.append(out)
        for i, down in enumerate(self.downs):
            out = down(out)
            out = self.blocks[i + 1](out)
            feats.append(out)
        return feats  # [f0(H/2), f1(H/4), f2(H/8), ...]


class Decoder(nn.Module):
    def __init__(self, chs):
        super().__init__()
        rev = list(reversed(chs))  # deepest -> shallowest
        self.ups = nn.ModuleList()
        self.fuse = nn.ModuleList()
        for i in range(len(rev) - 1):
            self.ups.append(nn.ConvTranspose2d(rev[i], rev[i + 1], 2, 2))
            self.fuse.append(ConvBN(rev[i + 1] + rev[i + 1], rev[i + 1], 3, 1, 1))

    def forward(self, feats):
        x = feats[-1]
        for i, (up, fuse) in enumerate(zip(self.ups, self.fuse)):
            x = up(x)
            skip = feats[-(i + 2)]
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear',
                                  align_corners=False)
            x = fuse(torch.cat([x, skip], dim=1))
        return x


class LSFNet(nn.Module):
    """Lightweight Spectral-directional Fusion Network (proposed backbone).

    Parameters ~1.11 M. Input (B,1,H,W) -> logits (B,1,H,W).
    """

    def __init__(self, cin=1, chs=(64, 96, 144, 216)):
        super().__init__()
        self.encoder = Encoder(cin, chs)
        self.decoder = Decoder(chs)
        self.head = nn.Conv2d(chs[0], 1, 1)

    def forward(self, x):
        feats = self.encoder(x)
        out = self.decoder(feats)
        out = F.interpolate(out, scale_factor=2, mode='bilinear',
                            align_corners=False)
        return self.head(out)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    m = LSFNet()
    x = torch.randn(2, 1, 256, 256)
    y = m(x)
    print('output', y.shape)
    print('params (M)', count_params(m) / 1e6)
