#!/usr/bin/env python3
"""Group A, descriptive read (one seed): table + curves. Reads NCC and Hamilton8 trees.
Excludes the cancelled official-split CrackSeg9k runs (addendum A)."""
import glob, json, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results"
OUT = f"{B}/revision_groupA_read"
ARMS = ["dyn_rl", "fixed_rl", "sched", "entropy", "random", "rand_filt"]
COL = dict(zip(ARMS, ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23"]))
DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k (photo split)"), ("omnicrack30k", "OmniCrack30k")]
runs = {}
for root in ("revision_2026-12", "revision_2026-12_ham"):
    for p in glob.glob(f"{B}/{root}/**/rv_*.json", recursive=True):
        j = json.load(open(p)); c = j["config"]; ds = c["dataset"]
        if ds == "crackseg9k": continue           # official split, cancelled (addendum A)
        arm = c["experiment_name"][3:].split(f"{ds}_", 1)[1].rsplit("_s", 1)[0]
        h = j["history"]
        assert (ds, arm) not in runs, (ds, arm, p)
        runs[ds, arm] = dict(final=h["final_test_metrics"]["f1"], curve=h.get("test_curve_f1", []),
                             labelled=h.get("test_curve_labeled", []), cluster="Hamilton8" if "_ham" in root else "NCC",
                             budget=h.get("cycle_budget"), file=os.path.relpath(p, B))
json.dump({f"{d}|{a}": v for (d, a), v in runs.items()}, open(f"{OUT}/groupA.json", "w"), indent=1)
S, T1, T2, G = "#191919", "#efefef", "#9c9c9c", "#333333"
fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=S)
for ax, (ds, name) in zip(axs, DS):
    ax.set_facecolor(S)
    for arm in ARMS:
        r = runs.get((ds, arm))
        if not r: continue
        ax.plot(range(len(r["curve"])), r["curve"], color=COL[arm], lw=2, marker="o", ms=4,
                label=f"{arm}: {r['final']:.3f}")
    f = runs.get((ds, "full"))
    if f:
        ax.axhline(f["final"], color=T2, lw=1.5, ls="--", label=f"all labels: {f['final']:.3f}")
    ax.set_title(name, color=T1, fontsize=11, loc="left"); ax.set_xlabel("cycle", color=T2)
    ax.set_xticks(range(9)); ax.grid(axis="y", color=G, lw=0.8); ax.tick_params(colors=T2)
    for s in ax.spines.values(): s.set_visible(False)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8.5, title="final test F1", title_fontsize=8.5)
    leg.get_title().set_color(T2)
    for t in leg.get_texts(): t.set_color(T1)
axs[0].set_ylabel("test F1", color=T2)
fig.suptitle("Group A (one seed, descriptive): test F1 per cycle. Differences below ~0.1 are within run-to-run noise",
             color=T1, fontsize=11, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{OUT}/groupA_curves.png", dpi=150, facecolor=S)
for ds, name in DS:
    print(name, " | ".join(f"{a} {runs[ds, a]['final']:.3f} ({runs[ds, a]['cluster']})" for a in ARMS + ["full"] if (ds, a) in runs))
