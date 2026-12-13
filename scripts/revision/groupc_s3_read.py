#!/usr/bin/env python3
"""Group C stage 3 reading (pre-registration 2026-12-11_preregistration_groupC.md section 3; addendum B for C5, C6).

U = F1_test(model at stop) - lam * labels used / (8 b0), lam = 0.1. Labels used = sum of the per-cycle budgets
(pool labels bought after the initial set; the same initial set in every arm). Model at stop = last test point
(cycles with 0 labels are skipped: no training, no test point). E+F = stage 1's even arm (rand_filt, even budget).
Contrasts per dataset: C1 B+F - E+F, C2 E+S - E+F, C3 B+S - E+F, C4 B+S - B+F, C5 Bg+F - B+F, C6 Bg+F - E+F.
Words as Group B (all 3 seeds same sign and 95 % bootstrap over test images excludes 0; cost fixed per run).
Usage: groupc_s3_read.py <out dir (must not exist)>
"""
import glob, json, os, re, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_C"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/S3_read"
os.makedirs(OUT, exist_ok=False)
SEEDS = [42, 123, 2026]
DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k (photo split)"), ("omnicrack30k", "OmniCrack30k")]
CON = [("C1", "BF", "EF"), ("C2", "ES", "EF"), ("C3", "BS", "EF"), ("C4", "BS", "BF"), ("C5", "BgF", "BF"),
       ("C6", "BgF", "EF")]
NAME = dict(EF="E+F", ES="E+S", BF="B+F", BS="B+S", BgF="Bg+F")
NB = 1000

runs = {}
for f in glob.glob(f"{ROOT}/S3/*/*/rvC3_*.json") + glob.glob(f"{ROOT}/S1/*/*/rvC_*_even_s*.json"):
    j = json.load(open(f)); c = j["config"]; h = j["history"]; ds = c["dataset"]
    m = re.match(rf"rvC3?_{ds}_(?P<arm>[A-Za-z]+)_s(?P<seed>\d+)$", c["experiment_name"])
    arm = "EF" if m["arm"] == "even" else m["arm"]; seed = int(m["seed"])
    assert (ds, arm, seed) not in runs, f
    pi = np.array(h["test_curve_per_image"][-1], dtype=np.int64)
    runs[ds, arm, seed] = dict(pi=pi, budget=h["cycle_budget"], labels=int(sum(h["cycle_budget"])),
                               b0=(h.get("groupc") or {}).get("b0"), final=h["final_test_metrics"]["f1"],
                               curve=h.get("test_curve_f1", []), file=os.path.relpath(f, ROOT))


def f1(c):
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


res, desc = {}, {}
rng = np.random.default_rng(0)
for ds, _ in DS:
    b0 = {r["b0"] for (d, a, s), r in runs.items() if d == ds and r["b0"]}
    assert len(b0) == 1, (ds, b0); b0 = b0.pop()
    for (d, a, s), r in runs.items():
        if d != ds: continue
        assert abs(f1(r["pi"].sum(0)) - r["final"]) < 1e-4, (d, a, s)       # model at stop = reported model
        r["share"] = r["labels"] / (8 * b0)
        r["stop"] = next((i for i, k in enumerate(r["budget"]) if k == 0), None)  # first cycle with no labels
    n = {len(r["pi"]) for (d, a, s), r in runs.items() if d == ds}
    assert len(n) == 1, (ds, n); n = n.pop()
    idx = rng.integers(0, n, size=(NB, n))
    for lam in (0.1, 0.05, 0.2):
        for cid, a, b in CON:
            seeds = [s for s in SEEDS if (ds, a, s) in runs and (ds, b, s) in runs]
            A = [runs[ds, a, s] for s in seeds]; Bb = [runs[ds, b, s] for s in seeds]
            per = [f1(x["pi"].sum(0)) - lam * x["share"] - (f1(y["pi"].sum(0)) - lam * y["share"]) for x, y in zip(A, Bb)]
            boot = np.mean([f1(x["pi"][idx].sum(1)) - lam * x["share"] - (f1(y["pi"][idx].sum(1)) - lam * y["share"])
                            for x, y in zip(A, Bb)], axis=0)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            w = ("descriptive (fewer than 3 seeds)" if len(seeds) < 3 else "higher" if all(p > 0 for p in per) and lo > 0
                 else "lower" if all(p < 0 for p in per) and hi < 0 else "no clear difference")
            dF1 = float(np.mean([f1(x["pi"].sum(0)) - f1(y["pi"].sum(0)) for x, y in zip(A, Bb)]))
            res[f"{ds}|{cid}|lam={lam}"] = dict(A=NAME[a], B=NAME[b], seeds=seeds, per_seed=[round(float(p), 4) for p in per],
                                                mean=round(float(np.mean(per)), 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                                                word=w, mean_dF1=round(dF1, 4))
    for a in NAME:
        rs = [runs[ds, a, s] for s in SEEDS if (ds, a, s) in runs]
        desc[f"{ds}|{NAME[a]}"] = dict(final_f1=[round(r["final"], 4) for r in rs], share=[round(r["share"], 3) for r in rs],
                                       U=[round(r["final"] - 0.1 * r["share"], 4) for r in rs],
                                       budgets=[r["budget"] for r in rs], first_zero_cycle=[r["stop"] for r in rs])
json.dump(dict(b0_rule="labels/(8 b0)", contrasts=res, descriptive=desc,
               files={f"{d}|{a}|{s}": r["file"] for (d, a, s), r in runs.items()}), open(f"{OUT}/stage3.json", "w"), indent=1)

# chart: U and labels per arm, then contrasts (lam = 0.1)
S, T1, T2, G = "#191919", "#efefef", "#9c9c9c", "#333333"
COL = dict(EF="#9c9c9c", ES="#00a888", BF="#338ced", BS="#a77bf3", BgF="#e76624")
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), facecolor=S)
for j, (ds, name) in enumerate(DS):
    ax = axs[0, j]; ax.set_facecolor(S)
    for i, a in enumerate(NAME):
        rs = [runs[ds, a, s] for s in SEEDS]
        for r in rs:
            ax.scatter(r["share"], r["final"] - 0.1 * r["share"], color=COL[a], s=40, edgecolor=S, lw=1.5, zorder=3)
        ax.scatter([], [], color=COL[a], s=40, label=NAME[a])
    ax.set_title(name, color=T1, fontsize=11, loc="left"); ax.set_xlabel("share of the label budget used", color=T2)
    ax.grid(color=G, lw=0.8); ax.tick_params(colors=T2)
    for sp in ax.spines.values(): sp.set_visible(False)
    if j == 0:
        ax.set_ylabel("U = test F1 − 0.1 × share", color=T2)
        leg = ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        for t in leg.get_texts(): t.set_color(T1)
    ax = axs[1, j]; ax.set_facecolor(S); ax.axvline(0, color=T2, lw=1)
    WC = {"higher": "#0aac23", "lower": "#e24d8b"}
    for i, (cid, a, b) in enumerate(CON):
        r = res[f"{ds}|{cid}|lam=0.1"]; y = len(CON) - 1 - i; c = WC.get(r["word"], T2)
        ax.plot(r["ci"], [y, y], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r["mean"], y, "o", color=c, ms=7, mec=S, mew=2)
        for p in r["per_seed"]: ax.plot(p, y, "|", color=T1, ms=8, alpha=0.6)
    ax.set_yticks(range(len(CON)))
    ax.set_yticklabels([f"{cid} {NAME[a]} − {NAME[b]}" for cid, a, b in CON][::-1] if j == 0 else [], color=T1, fontsize=9)
    ax.set_xlabel("difference in U", color=T2); ax.grid(axis="x", color=G, lw=0.8); ax.tick_params(colors=T2)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.suptitle("Group C stage 3 (real runs, 3 seeds). Top: each run's U against labels used. Bottom: contrasts "
             "(dot mean, bar 95 % bootstrap over test images, ticks seeds; green higher, pink lower, grey no clear difference)",
             color=T1, fontsize=10, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/stage3.png", dpi=150, facecolor=S)

for ds, name in DS:
    print(f"== {name}")
    for a in NAME:
        d = desc[f"{ds}|{NAME[a]}"]
        print(f"  {NAME[a]:5s} F1 {d['final_f1']}  share {d['share']}  U {d['U']}")
    for cid, a, b in CON:
        for lam in (0.1, 0.05, 0.2):
            r = res[f"{ds}|{cid}|lam={lam}"]
            if lam == 0.1:
                print(f"  {cid} {NAME[a]}-{NAME[b]}: {r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] {r['per_seed']} -> {r['word']}  (dF1 {r['mean_dF1']:+.3f})", end="")
            else:
                print(f" | lam {lam}: {r['mean']:+.3f} {r['word']}", end="")
        print()
