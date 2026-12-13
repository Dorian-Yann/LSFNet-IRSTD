"""Evaluation metrics for infrared small target detection.

Implements the standard community metrics:
* pixel-level IoU / mIoU and F1 over the test set,
* Pd (probability of detection) and Fa (false-alarm rate), computed
  target-centred: a GT target is "detected" when its mask overlaps a predicted
  connected component, and every predicted component not matching any GT
  target counts as a false alarm.

The Pd/Fa implementation follows the protocol widely used in the IRSTD
literature (e.g. MSHNet, DNANet), operating on connected components.
"""
import numpy as np
from scipy import ndimage


def _components(binary):
    """Label connected components, return (label_map, count)."""
    lbl, n = ndimage.label(binary)
    return lbl, n


def pixel_metrics(pred_bin, gt_bin):
    """Return dict with TP/FP/FN/TN pixel counts for IoU / F1 aggregation."""
    pred_bin = pred_bin.astype(bool)
    gt_bin = gt_bin.astype(bool)
    tp = int(np.logical_and(pred_bin, gt_bin).sum())
    fp = int(np.logical_and(pred_bin, ~gt_bin).sum())
    fn = int(np.logical_and(~pred_bin, gt_bin).sum())
    tn = int(np.logical_and(~pred_bin, ~gt_bin).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn)


def target_metrics(pred_bin, gt_bin, min_overlap=0.5):
    """Compute per-image detection events for Pd / Fa aggregation.

    Returns (detected_targets, total_targets, false_alarms).
    A GT target (connected component of gt) is detected if the fraction of its
    pixels covered by any prediction >= ``min_overlap``.
    """
    gt_lbl, n_gt = _components(gt_bin)
    pred_lbl, n_pred = _components(pred_bin)

    detected = 0
    for i in range(1, n_gt + 1):
        tgt = (gt_lbl == i)
        overlap = np.logical_and(tgt, pred_bin.astype(bool)).sum()
        if tgt.sum() > 0 and overlap / tgt.sum() >= min_overlap:
            detected += 1

    false_alarms = 0
    for j in range(1, n_pred + 1):
        comp = (pred_lbl == j)
        if np.logical_and(comp, gt_bin.astype(bool)).sum() == 0:
            false_alarms += 1

    return detected, n_gt, false_alarms


def aggregate_iou(counts):
    tp = sum(c['tp'] for c in counts)
    fp = sum(c['fp'] for c in counts)
    fn = sum(c['fn'] for c in counts)
    iou = tp / max(tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return iou, f1


def compute_all(pred_masks, gt_masks, min_overlap=0.5):
    """Aggregate IoU, mIoU, F1, Pd, Fa over a list of (pred, gt) pairs.

    pred_masks/gt_masks: lists of binary (bool/0-1) 2-D arrays.

    Returns a dual-protocol metric block:

    * ``iou``  : micro (pixel-aggregate) IoU over the whole set;
    * ``miou`` : macro (per-image) IoU, the protocol used by BasicIRSTD;
    * ``fa``   : component-count false alarms (predicted connected
      components disjoint from all GT targets);
    * ``fa_pix_rate`` : pixel-level false-alarm rate, false-positive
      pixels / total pixels, matching the community's Fa (x10^-6)
      convention.
    """
    counts = [pixel_metrics(p, g) for p, g in zip(pred_masks, gt_masks)]
    iou, f1 = aggregate_iou(counts)
    per_iou = [c['tp'] / max(c['tp'] + c['fp'] + c['fn'], 1)
               for c in counts]
    miou = float(np.mean(per_iou)) if per_iou else 0.0
    det = tot = fa = fp_pix = 0
    n_pix = 0
    for p, g in zip(pred_masks, gt_masks):
        d, t, f = target_metrics(p, g, min_overlap)
        det += d; tot += t; fa += f
        fp_pix += int(np.logical_and(p.astype(bool),
                                     ~g.astype(bool)).sum())
        n_pix += int(g.size)
    pd = det / max(tot, 1)
    fa_pix_rate = fp_pix / max(n_pix, 1)
    return dict(iou=iou, miou=miou, f1=f1, pd=pd, fa=fa,
                fp_pixels=fp_pix, fa_pix_rate=fa_pix_rate,
                total_targets=tot, detected=det, false_alarms=fa)
