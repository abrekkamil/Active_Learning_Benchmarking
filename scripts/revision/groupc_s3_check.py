#!/usr/bin/env python3
# Group C stage 3: independent check of groupc_s3_read.py (written 13 Dec 2026 after the read). Usage: python3 -I groupc_s3_check.py
# Independent recompute of the contrast words (own bootstrap, own seed) + training-noise size from cycle 0.
import glob, json, re, numpy as np
R = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_C"
B0 = dict(deepcrack=6, crackseg9k_pg=144, omnicrack30k=279)
runs = {}
for f in glob.glob(f"{R}/S3/*/*/rvC3_*.json") + glob.glob(f"{R}/S1/*/*/rvC_*_even_s*.json"):
    j = json.load(open(f)); c, h = j["config"], j["history"]
    m = re.search(r"_(even|ES|BF|BS|BgF)_s(\d+)$", c["experiment_name"])
    runs[c["dataset"], {"even": "EF"}.get(m[1], m[1]), int(m[2])] = h
ref = json.load(open(f"{R}/S3_read/stage3.json"))["contrasts"]
CON = dict(C1=("BF","EF"), C2=("ES","EF"), C3=("BS","EF"), C4=("BS","BF"), C5=("BgF","BF"), C6=("BgF","EF"))
rng = np.random.default_rng(12345)
def f1(tp, fp, fn): return 2*tp/np.maximum(2*tp+fp+fn, 1)
diff = 0
for d in B0:
    n = len(runs[d, "EF", 42]["test_curve_per_image"][-1])
    idx = rng.integers(0, n, size=(2000, n))
    for lam in (0.1, 0.05, 0.2):
        for cid, (a, b) in CON.items():
            per, boots = [], []
            for s in (42, 123, 2026):
                def u(h, I=None):
                    x = np.asarray(h["test_curve_per_image"][-1], float)
                    x = x if I is None else x[I]
                    sh = sum(h["cycle_budget"]) / (8 * B0[d])
                    return f1(*x.sum(-2).T) - lam * sh
                per.append(u(runs[d, a, s]) - u(runs[d, b, s]))
                boots.append(u(runs[d, a, s], idx) - u(runs[d, b, s], idx))
            lo, hi = np.percentile(np.mean(boots, 0), [2.5, 97.5])
            w = "higher" if min(per) > 0 and lo > 0 else "lower" if max(per) < 0 and hi < 0 else "no clear difference"
            r = ref[f"{d}|{cid}|lam={lam}"]
            ok = w == r["word"] and abs(np.mean(per) - r["mean"]) < 1e-3
            diff += not ok
            if lam == 0.1 or not ok:
                print(f"{d[:9]:9s} {cid} lam={lam}: mean {np.mean(per):+.4f} CI [{lo:+.4f},{hi:+.4f}] {w:20s} ref {r['mean']:+.4f} {r['ci']} {r['word']}{'' if ok else '  <-- DIFFERS'}")
print("word/mean differences vs the reader:", diff)
print("\n== training noise: cycle-0 F1 of the 5 arms (identical training up to GPU nondeterminism) ==")
for d in B0:
    for s in (42, 123, 2026):
        v = [runs[d, a, s]["test_curve_f1"][0] for a in ("EF","ES","BF","BS","BgF")]
        print(d[:9], s, "range %.3f  sd %.3f" % (max(v)-min(v), np.std(v, ddof=1)), np.round(v, 3))
