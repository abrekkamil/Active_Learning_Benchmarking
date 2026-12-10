"""B6 shared measures (revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md). Masks are boolean arrays at the
model's 256 px (the loader's own resize and threshold); predictions are argmax == 1.

  gt_widths(gt)          medial-axis skeleton of the ground truth and the local width (2 x distance) at each pixel
  thin_counts(...)       per width bin: skeleton pixels, and those with a predicted crack pixel within `tol` px
  cldice_counts(p, g)    the four counts behind clDice (pooled over images by summing)
  components(m)          8-connected crack components
  cost_stats(m)          crack pixels, traced length (skeletonize pixels), components, empty
"""
import numpy as np
from scipy import ndimage
from skimage.morphology import medial_axis, skeletonize

BINS = ("thin", "medium", "wide")


def gt_widths(gt):
    """(skeleton bool array, width at each skeleton pixel as a 1-D array in raster order)."""
    gt = np.asarray(gt, bool)
    if not gt.any():
        return np.zeros_like(gt), np.zeros(0, np.float32)
    skel, dist = medial_axis(gt, return_distance=True)
    return skel, (2.0 * dist[skel]).astype(np.float32)


def bin_of(widths, edges):
    """0 thin (w <= e1), 1 medium (e1 < w <= e2), 2 wide (w > e2)."""
    return np.digitize(widths, [edges[0], edges[1]], right=True)


def thin_counts(gt, pred, edges, tol=2.0):
    """Per bin [total skeleton pixels, hits]; a hit = a predicted crack pixel within `tol` px (Euclidean)."""
    skel, w = gt_widths(gt)
    out = np.zeros((3, 2), np.int64)
    if not skel.any():
        return out
    pred = np.asarray(pred, bool)
    if pred.any():
        d = ndimage.distance_transform_edt(~pred)
        hit = d[skel] <= tol
    else:
        hit = np.zeros(int(skel.sum()), bool)
    b = bin_of(w, edges)
    for k in range(3):
        out[k, 0] = int((b == k).sum()); out[k, 1] = int(((b == k) & hit).sum())
    return out


def cldice_counts(pred, gt):
    """[skel(pred) in gt, |skel(pred)|, skel(gt) in pred, |skel(gt)|]."""
    pred = np.asarray(pred, bool); gt = np.asarray(gt, bool)
    sp = skeletonize(pred) if pred.any() else np.zeros_like(pred)
    sg = skeletonize(gt) if gt.any() else np.zeros_like(gt)
    return [int((sp & gt).sum()), int(sp.sum()), int((sg & pred).sum()), int(sg.sum())]


def cldice(c):
    """clDice from (summed) counts; nan when undefined."""
    a, b, x, y = c
    if b == 0 or y == 0:
        return float("nan")
    tprec, tsens = a / b, x / y
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def components(m):
    m = np.asarray(m, bool)
    return int(ndimage.label(m, structure=np.ones((3, 3)))[1]) if m.any() else 0


def cost_stats(m):
    m = np.asarray(m, bool)
    if not m.any():
        return dict(pixels=0, length=0, components=0, empty=1)
    return dict(pixels=int(m.sum()), length=int(skeletonize(m).sum()), components=components(m), empty=0)


def interp_f1(x, xs, counts):
    """F1 at cumulative cost x, linear between the two neighbouring curve points; counts[i] = pooled (tp, fp, fn)
    at xs[i] (xs increasing). Interpolates the counts, then forms F1. None if x is outside [xs[0], xs[-1]]."""
    xs = np.asarray(xs, float)
    if x < xs[0] or x > xs[-1]:
        return None
    j = int(np.searchsorted(xs, x, side="left"))
    if xs[j] == x:
        tp, fp, fn = counts[j]
    else:
        t = (x - xs[j - 1]) / (xs[j] - xs[j - 1])
        tp, fp, fn = [(1 - t) * a + t * b for a, b in zip(counts[j - 1], counts[j])]
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)
