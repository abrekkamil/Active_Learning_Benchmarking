#!/usr/bin/env python3
"""CPU tests for scripts/revision/b6_lib.py on drawn masks of known geometry (addendum D, section 8 item 4)."""
import math, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import b6_lib as L  # noqa: E402


def hline(width, n=256, y=128, x0=20, x1=236):
    m = np.zeros((n, n), bool)
    m[y - width // 2: y - width // 2 + width, x0:x1] = True
    return m


def main():
    # widths: a horizontal bar of width w has medial-axis width close to w
    for w in (1, 3, 5, 9):
        skel, ws = L.gt_widths(hline(w))
        med = float(np.median(ws))
        assert abs(med - w) <= 1.5, (w, med)
    # bins: digitize with right edges
    assert list(L.bin_of(np.array([1, 2, 3, 4, 7, 8]), (2, 7))) == [0, 0, 1, 1, 1, 2]
    # thin recall: exact prediction hits all; prediction shifted by 2 px still hits (tol 2); by 4 px misses
    gt = hline(1); edges = (2.0, 6.0)
    c = L.thin_counts(gt, gt, edges); assert c[0, 0] > 150 and c[0, 1] == c[0, 0], c
    c = L.thin_counts(gt, np.roll(gt, 2, axis=0), edges); assert c[0, 1] == c[0, 0], c
    c = L.thin_counts(gt, np.roll(gt, 4, axis=0), edges); assert c[0, 1] == 0, c
    c = L.thin_counts(gt, np.zeros_like(gt), edges); assert c[0, 1] == 0 and c[0, 0] > 0
    # a thin and a wide crack land in different bins
    two = hline(1, y=60) | hline(11, y=180)
    c = L.thin_counts(two, two, edges)
    assert c[0, 0] > 150 and c[2, 0] > 150 and c[:, 1].sum() == c[:, 0].sum(), c
    # clDice: identical masks -> 1; disjoint -> 0; empty gt -> nan
    assert abs(L.cldice(L.cldice_counts(hline(3), hline(3))) - 1.0) < 1e-9
    assert L.cldice(L.cldice_counts(hline(3, y=40), hline(3, y=200))) == 0.0
    assert math.isnan(L.cldice(L.cldice_counts(hline(3), np.zeros((256, 256), bool))))
    # components and cost
    assert L.components(two) == 2 and L.components(np.zeros((8, 8), bool)) == 0
    cs = L.cost_stats(hline(3)); assert cs["components"] == 1 and 200 <= cs["length"] <= 220 and cs["empty"] == 0
    assert L.cost_stats(np.zeros((8, 8), bool)) == dict(pixels=0, length=0, components=0, empty=1)
    # interpolation of F1 along a curve of pooled counts
    xs = [100, 200, 300]; counts = [(10, 10, 10), (20, 10, 10), (30, 10, 10)]
    assert abs(L.interp_f1(200, xs, counts) - 40 / 60) < 1e-12
    assert abs(L.interp_f1(150, xs, counts) - 30 / 50) < 1e-12   # tp 15, fp 10, fn 10
    assert L.interp_f1(99, xs, counts) is None and L.interp_f1(301, xs, counts) is None
    print("ALL PASS")


if __name__ == "__main__":
    main()
