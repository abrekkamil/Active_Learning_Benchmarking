#!/usr/bin/env python3
"""Group C readings (pre-registration section 3). lam = 0.1; U = F1_test(model at stop) - lam * labels used / (8 b0).

  stage0 <B1 results dir> [--out f.json]   stop room from the finished B1 curves (rand_filt, fixed_rl):
      per run, stop cycle k* = argmax_k [F1_R(k) - lam k/8] (R only, ties earliest); S0 = U(k*) - U(8).
  stage1 <S1 results dir> [--out f.json]   schedule room: U(front) - U(even), U(back) - U(even) (equal labels).

Words: "higher" if the difference is > 0 for all 3 seeds and the 95 % bootstrap interval (1,000 resamples of test
images, F1 from pooled per-image counts, averaged over seeds; cost terms fixed) is above 0; "lower" the other way;
otherwise "no clear difference". Fewer than 3 seeds: descriptive only, no word.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

LAM = 0.1
B = 1000


def runs(root, pattern):
    out = {}
    for f in glob.glob(os.path.join(root, "*", "*", "*.json")):
        m = re.match(pattern, os.path.basename(f))
        if not m:
            continue
        h = json.load(open(f))
        h = h.get("history", h)
        if "test_curve_per_image" not in h or len(h.get("test_curve_cycle", [])) < 2:
            continue
        out.setdefault(m.groupdict()["key"], {})[int(m.group("seed"))] = h
    return out


def f1(c):
    tp, fp, fn = c[..., 0].sum(-1), c[..., 1].sum(-1), c[..., 2].sum(-1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def word(diffs_seed, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    if len(diffs_seed) < 3:
        return "descriptive (fewer than 3 seeds)", lo, hi
    if all(d > 0 for d in diffs_seed) and lo > 0:
        return "higher", lo, hi
    if all(d < 0 for d in diffs_seed) and hi < 0:
        return "lower", lo, hi
    return "no clear difference", lo, hi


def contrast(pairs, rng):
    """pairs: list over seeds of (counts_A [n,3], counts_B [n,3], cost_A, cost_B). Same test images in every pair."""
    n = pairs[0][0].shape[0]
    idx = rng.integers(0, n, size=(B, n))
    per_seed = [float(f1(a) - ca - (f1(b) - cb)) for a, b, ca, cb in pairs]
    boot = np.mean([f1(a[idx]) - ca - (f1(b[idx]) - cb) for a, b, ca, cb in pairs], axis=0)
    w, lo, hi = word(per_seed, boot)
    return dict(diff=float(np.mean(per_seed)), per_seed=per_seed, ci=[float(lo), float(hi)], word=w)


def stage0(root, rng):
    res = {}
    rr = runs(root, r"rvB_(?P<key>(?P<ds>.+)_(rand_filt|fixed_rl))_s(?P<seed>\d+)_")
    for key, seeds in sorted(rr.items()):
        pairs, info = [], {}
        for s, h in sorted(seeds.items()):
            v = np.array(h["val_F1"], dtype=float)
            ks = np.arange(len(v))
            kstar = int(np.argmax(v - LAM * ks / 8))
            pi = np.array(h["test_curve_per_image"], dtype=float)
            last = len(pi) - 1
            pairs.append((pi[kstar], pi[last], LAM * kstar / 8, LAM * last / 8))
            info[s] = dict(k_star=kstar, f1_test_kstar=float(f1(pi[kstar])), f1_test_end=float(f1(pi[last])),
                           f1R=[round(x, 4) for x in v])
        res[key] = dict(S0=contrast(pairs, rng), runs=info)
    return res


def stage1(root, rng):
    res = {}
    rr = runs(root, r"rvC_(?P<key>.+_(even|front|back))_s(?P<seed>\d+)_")
    for ds in sorted({k.rsplit("_", 1)[0] for k in rr}):
        even = rr.get(f"{ds}_even", {})
        for kind in ("front", "back"):
            other = rr.get(f"{ds}_{kind}", {})
            seeds = sorted(set(even) & set(other))
            if not seeds:
                continue
            pairs = [(np.array(other[s]["test_curve_per_image"][-1], float),
                      np.array(even[s]["test_curve_per_image"][-1], float), 0.0, 0.0) for s in seeds]
            res[f"{ds}: {kind} - even"] = dict(contrast(pairs, rng), seeds=seeds,
                                                budgets={s: other[s].get("cycle_budget") for s in seeds})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stage0", "stage1"])
    ap.add_argument("root")
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(20261211)
    res = (stage0 if a.stage == "stage0" else stage1)(a.root, rng)
    for k, v in res.items():
        c = v.get("S0", v)
        print(f"{k:40s} {c['diff']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] {c['word']}  per seed "
              + " ".join(f"{d:+.3f}" for d in c["per_seed"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
