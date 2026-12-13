"""Losses for IRSTD segmentation: BCE + Soft-IoU and the consistency losses.

The supervised segmentation loss follows the community convention of combining
binary cross-entropy with a soft IoU term; the semi-supervised part adds a
confidence-weighted consistency loss on unlabeled images (the frequency-guided
confidence weighting is the proposed contribution, see
``frequency_confidence`` below).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def bce_loss(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target)


def soft_iou_loss(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(-2, -1))
    union = prob.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) - inter
    iou = (inter + eps) / (union + eps)
    return 1.0 - iou.mean()


def seg_loss(logits, target, bce_w=0.3, iou_w=0.7):
    """Combined BCE + Soft-IoU loss (community-standard weights)."""
    return bce_w * bce_loss(logits, target) + iou_w * soft_iou_loss(logits, target)


def frequency_confidence(img, pseudo_mask, k=6):
    """Compute a per-image confidence from high-frequency energy.

    Small targets concentrate energy in high frequencies. We compute a
    high-pass map by subtracting a low-pass (mean-filtered) version of the
    input, then normalise its statistics to derive the pseudo-label's
    confidence. The implementation pads with reflection so the high-pass map
    keeps the exact input size.
    """
    pad = k // 2
    # reflection-pad to keep size with an even kernel
    padded = F.pad(img, (pad, pad - 1, pad, pad - 1), mode='reflect')
    blur = F.avg_pool2d(padded, k, stride=1)
    blur = F.interpolate(blur, size=img.shape[-2:], mode='bilinear',
                         align_corners=False)
    hp = (img - blur).abs().clamp(0, None)
    B = hp.shape[0]
    conf = torch.zeros_like(pseudo_mask)
    for b in range(B):
        m = pseudo_mask[b].bool().squeeze(0)
        h = hp[b].squeeze(0)
        if m.sum() > 0:
            inside = h[m].mean()
            outside = h[~m].mean() if (~m).sum() > 0 else \
                torch.tensor(0.0, device=hp.device)
            c = (inside / (inside + outside + 1e-6)).item()
        else:
            c = 0.0
        conf[b] = c * pseudo_mask[b] + (1.0 - c) * (1.0 - pseudo_mask[b])
    return conf


def consistency_loss(student_logits, teacher_probs, conf):
    """Confidence-weighted BCE between student and teacher predictions."""
    bce = F.binary_cross_entropy_with_logits(
        student_logits, teacher_probs, reduction='none')
    return (bce * conf).mean()
