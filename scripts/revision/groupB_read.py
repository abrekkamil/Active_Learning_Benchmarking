#!/usr/bin/env python3
"""Group B reading, B1 + B3 (pre-registration 2026-12-10_preregistration_groupB.md, section 8).

Primary: final test F1 (pooled crack pixels) of the end-of-cycle-8 model. Contrast A - B per dataset.
Words: "higher" if A - B > 0 for all 3 seeds AND the 95 % bootstrap interval is above 0 (1,000 resamples of test
images; in each resample F1 from pooled per-image counts, per seed, then averaged over seeds); "lower" the other way;
otherwise "no clear difference". A contrast with fewer than 3 seeds gets no word ("pending").
Usage: groupB_read.py [B1 root] [B3 root] [out dir]   (out dir must not exist)
"""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

B = "/home3/vzcl68/Code/Active_Learning_Benchmarking"
R1 = sys.argv[1] if len(sys.argv) > 1 else f"{B}/results/revision_B_ham/B1"
R3 = sys.argv[2] if len(sys.argv) > 2 else f"{B}/results/revision_B_ham/B3"
OUT = sys.argv[3] if len(sys.argv) > 3 else f"{B}/results/revision_B_read"
os.makedirs(OUT, exist_ok=False)
SEEDS = [42, 123, 2026]
DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k (photo split)"), ("omnicrack30k", "OmniCrack30k")]
ARMS = ["dyn_rl", "sched", "fixed_rl", "entropy", "random", "rand_filt", "coreset"]
CONTRASTS = [("P1", "fixed_rl", "rand_filt"), ("P2", "rand_filt", "random"), ("P3", "dyn_rl", "fixed_rl"),
             ("P5", "sched", "rand_filt"), ("P4a", "fixed_rl", "entropy"), ("P4b", "fixed_rl", "random"),
             ("P4c", "dyn_rl", "entropy"), ("P4d", "dyn_rl", "random"), ("B3a", "coreset", "random"),
             ("B3b", "fixed_rl", "coreset")]
NB = 1000

runs = {}
for root in (R1, R3):
    for p in glob.glob(f"{root}/**/rvB_*.json", recursive=True):
        j = json.load(open(p)); c = j["config"]; ds = c["dataset"]; h = j["history"]
        name = c["experiment_name"][4:]                      # <ds>_<arm>_s<seed>
        arm, seed = name.split(f"{ds}_", 1)[1].rsplit("_s", 1); seed = int(seed)
        assert (ds, arm, seed) not in runs, p
        pi = np.array(h["test_curve_per_image"][-1], dtype=np.int64) if arm != "full" else None
        runs[ds, arm, seed] = dict(final=h["final_test_metrics"]["f1"], curve=h.get("test_curve_f1", []),
                                   per_image=pi, budget=h.get("cycle_budget"), file=os.path.relpath(p, B))


def f1(c):                                                   # c [..., 3] = TP, FP, FN summed
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


for (ds, arm, s), r in runs.items():                         # pooled counts reproduce the logged F1 (V7)
    if r["per_image"] is not None:
        assert abs(f1(r["per_image"].sum(0)) - r["final"]) < 1e-4, (ds, arm, s)

res = {}
rng = np.random.default_rng(0)
for ds, _ in DS:
    n = {len(r["per_image"]) for (d, a, s), r in runs.items() if d == ds and r["per_image"] is not None}
    assert len(n) == 1, (ds, n); n = n.pop()
    idx = rng.integers(0, n, size=(NB, n))
    for cid, a, b in CONTRASTS:
        seeds = [s for s in SEEDS if (ds, a, s) in runs and (ds, b, s) in runs]
        if not seeds: continue
        diffs = [runs[ds, a, s]["final"] - runs[ds, b, s]["final"] for s in seeds]
        boot = np.mean([f1(runs[ds, a, s]["per_image"][idx].sum(1)) - f1(runs[ds, b, s]["per_image"][idx].sum(1))
                        for s in seeds], axis=0)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        if len(seeds) < 3: word = f"pending ({len(seeds)} of 3 seeds)"
        elif all(d > 0 for d in diffs) and lo > 0: word = "higher"
        elif all(d < 0 for d in diffs) and hi < 0: word = "lower"
        else: word = "no clear difference"
        res[f"{ds}|{cid}"] = dict(A=a, B=b, seeds=seeds, per_seed=[round(d, 4) for d in diffs],
                                  mean=round(float(np.mean(diffs)), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                                  word=word)

desc = {}
for ds, _ in DS:
    for arm in ARMS + ["full"]:
        rs = [runs[ds, arm, s] for s in SEEDS if (ds, arm, s) in runs]
        if not rs: continue
        d = dict(seeds=len(rs), final=[round(r["final"], 4) for r in rs], final_mean=round(float(np.mean([r["final"] for r in rs])), 4))
        if arm != "full":
            d["mean_c1_8"] = round(float(np.mean([np.mean(r["curve"][1:9]) for r in rs])), 4)
            if arm in ("dyn_rl", "sched"): d["budgets"] = [r["budget"] for r in rs]
        desc[f"{ds}|{arm}"] = d
json.dump(dict(contrasts=res, descriptive=desc, files={f"{d}|{a}|{s}": r["file"] for (d, a, s), r in runs.items()}),
          open(f"{OUT}/groupB_read.json", "w"), indent=1)

# ---- charts (dark surface, as the Group A chart) ----
S, T1, T2, G = "#191919", "#efefef", "#9c9c9c", "#333333"
COL = dict(zip(ARMS, ["#338ced", "#00a888", "#e76624", "#d28e05", "#e24d8b", "#0aac23", "#a77bf3"]))
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=S)
for ax, (ds, name) in zip(axs, DS):
    ax.set_facecolor(S)
    for arm in ARMS:
        cs = [runs[ds, arm, s]["curve"] for s in SEEDS if (ds, arm, s) in runs]
        if not cs: continue
        m = np.array(cs); mu = m.mean(0); x = np.arange(len(mu))
        ax.plot(x, mu, color=COL[arm], lw=2, marker="o", ms=3.5, label=f"{arm}: {mu[-1]:.3f}" + ("" if len(cs) == 3 else f" ({len(cs)} seeds)"))
        ax.fill_between(x, m.min(0), m.max(0), color=COL[arm], alpha=0.10, lw=0)
    fl = [runs[ds, "full", s]["final"] for s in SEEDS if (ds, "full", s) in runs]
    if fl: ax.axhline(np.mean(fl), color=T2, lw=1.5, ls="--", label=f"all labels: {np.mean(fl):.3f}")
    ax.set_title(name, color=T1, fontsize=11, loc="left"); ax.set_xlabel("cycle", color=T2)
    ax.set_xticks(range(9)); ax.grid(axis="y", color=G, lw=0.8); ax.tick_params(colors=T2)
    for sp in ax.spines.values(): sp.set_visible(False)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8, title="final test F1 (mean of seeds)", title_fontsize=8)
    leg.get_title().set_color(T2)
    for t in leg.get_texts(): t.set_color(T1)
axs[0].set_ylabel("test F1", color=T2)
fig.suptitle("Group B: test F1 per cycle, mean of 3 seeds (band = min to max)", color=T1, fontsize=11, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/groupB_curves.png", dpi=150, facecolor=S)

WC = {"higher": "#0aac23", "lower": "#e24d8b", "no clear difference": T2}
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), facecolor=S, sharey=True)
labels = [f"{cid}  {a} − {b}" for cid, a, b in CONTRASTS]
for ax, (ds, name) in zip(axs, DS):
    ax.set_facecolor(S); ax.axvline(0, color=T2, lw=1)
    for i, (cid, a, b) in enumerate(CONTRASTS):
        r = res.get(f"{ds}|{cid}")
        if not r: continue
        y = len(CONTRASTS) - 1 - i; c = WC.get(r["word"], "#d28e05")
        ax.plot(r["ci"], [y, y], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r["mean"], y, "o", color=c, ms=7, mec=S, mew=2)
        for d in r["per_seed"]: ax.plot(d, y, "|", color=T1, ms=8, alpha=0.6)
    ax.set_title(name, color=T1, fontsize=11, loc="left"); ax.set_xlabel("difference in final test F1", color=T2)
    ax.grid(axis="x", color=G, lw=0.8); ax.tick_params(colors=T2)
    for sp in ax.spines.values(): sp.set_visible(False)
axs[0].set_yticks(range(len(CONTRASTS))); axs[0].set_yticklabels(labels[::-1], color=T1, fontsize=9)
fig.suptitle("Group B contrasts: dot = mean of seeds, bar = 95 % bootstrap over test images, ticks = single seeds.  "
             "Green higher, pink lower, grey no clear difference, amber pending (seed rerun)",
             color=T1, fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/groupB_contrasts.png", dpi=150, facecolor=S)

for ds, name in DS:
    print(f"== {name}")
    for arm in ARMS + ["full"]:
        d = desc.get(f"{ds}|{arm}")
        if d: print(f"  {arm:10s} final {d['final_mean']:.3f} {d['final']}" + (f"  mean c1-8 {d['mean_c1_8']:.3f}" if "mean_c1_8" in d else ""))
    for cid, a, b in CONTRASTS:
        r = res.get(f"{ds}|{cid}")
        if r: print(f"  {cid:4s} {a}-{b}: {r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] seeds {r['per_seed']} -> {r['word']}")
