#!/usr/bin/env python3
"""Group C stage 1 chart: test F1 per cycle (mean of 3 seeds) and final F1 per seed, by schedule.
  python scripts/revision/groupc_s1_chart.py results/revision_C/S1 results/revision_C/S1_read/stage1.json <png>
"""
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k"), ("omnicrack30k", "OmniCrack30k")]
COL = {"even": "#257de0", "front": "#f47230", "back": "#6a4ce2"}
SEEDS = [42, 123, 2026]


def main(root, readf, png):
    if os.path.exists(png):
        raise SystemExit(f"refusing to overwrite {png}")
    read = json.load(open(readf))
    H = {}
    for f in glob.glob(os.path.join(root, "*", "*", "rvC_*.json")):
        m = re.match(r"rvC_(.+)_(even|front|back)_s(\d+)_", os.path.basename(f))
        h = json.load(open(f)); h = h.get("history", h)
        H[(m.group(1), m.group(2), int(m.group(3)))] = h
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666"})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
    for j, (d, title) in enumerate(DS):
        a = ax[0, j]
        for k in ("even", "front", "back"):
            curves = [H[(d, k, s)] for s in SEEDS]
            lab = np.array([np.cumsum([0] + list(h["cycle_budget"])) for h in curves], float).mean(0)
            f = np.array([h["test_curve_f1"] for h in curves], float)
            a.plot(lab, f.mean(0), color=COL[k], lw=2, marker="o", ms=3, label=f"{k}-loaded" if k != "even" else "even")
        a.set_title(f"{title}: test F1 by labels added (mean of 3 seeds)", loc="left", fontsize=10)
        a.set_xlabel("labels added"); a.grid(axis="y", color="#e5e5e5")
        if j == 0:
            a.set_ylabel("test F1"); a.legend(frameon=False, fontsize=8)
        a = ax[1, j]
        for i, k in enumerate(("even", "front", "back")):
            v = [H[(d, k, s)]["test_curve_f1"][-1] for s in SEEDS]
            a.scatter([i] * 3, v, color=COL[k], s=40, zorder=3)
            for s, y in zip(SEEDS, v):
                a.text(i + 0.08, y, str(s), fontsize=7, va="center", color="#666666")
            a.plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, color="#191919", lw=2)
        a.set_xticks(range(3)); a.set_xticklabels(["even", "front-loaded", "back-loaded"])
        words = [f"{kind}: {read[f'{d}: {kind} - even']['diff']:+.3f} {read[f'{d}: {kind} - even']['word']}"
                 for kind in ("front", "back")]
        a.set_title(f"{title}: final test F1 per seed (bar = mean)\n" + "; ".join(words), loc="left", fontsize=9)
        a.grid(axis="y", color="#e5e5e5")
        if j == 0:
            a.set_ylabel("final test F1")
    fig.suptitle("Group C stage 1 · schedule room · rand_filt, same total labels · words: all 3 seeds must agree",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:4])
