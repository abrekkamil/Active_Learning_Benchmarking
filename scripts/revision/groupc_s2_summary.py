#!/usr/bin/env python3
"""Group C stage 2: one summary chart over the three datasets (simulator only, descriptive).
  python scripts/revision/groupc_s2_summary.py results/revision_C/S2_ham results/revision_C/S2_ham/summary.png
Row 1: training, share of the label cap used and return per update. Row 2: evaluation curves (frozen policies).
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from groupc_s2_look import COL, NAME, pad  # noqa: E402

DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k"), ("omnicrack30k", "OmniCrack30k")]


def main(root, png):
    if os.path.exists(png):
        raise SystemExit(f"refusing to overwrite {png}")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666"})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
    for j, (d, title) in enumerate(DS):
        log = [json.loads(l) for l in open(os.path.join(root, d, "log.jsonl"))]
        ev = json.load(open(os.path.join(root, d, "eval.json")))
        look = json.load(open(os.path.join(root, d + "_look", "look.json")))
        u = [l["update"] + 1 for l in log]
        a = ax[0, j]
        a.plot(u, [l["used_frac"] for l in log], color="#f47230", lw=2, marker="o", ms=3,
               label="share of label cap used")
        a.plot(u, [l["stop_rate"] for l in log], color="#666666", lw=1.5, ls="--",
               label="share of episodes that stopped early")
        a.set_ylim(0, 1.05); a.set_xlabel("policy update")
        a.set_title(f"{title}: training of the budget/stop policy", loc="left", fontsize=10)
        a.grid(axis="y", color="#e5e5e5")
        if j == 0:
            a.legend(frameon=False, fontsize=8, loc="lower left")
        gain = look["arms"]["EF"]["gain"]
        a.text(0.98, 0.04, f"even budget gains {gain:.2f} F1 on R\nλ prices the whole cap at 0.10",
               transform=a.transAxes, ha="right", va="bottom", fontsize=8, color="#191919")
        a = ax[1, j]
        b0 = ev["EF"]["k"][0][0]
        for m in ("EF", "ES", "BF", "BS"):
            kk, f = pad(ev[m])
            ks = np.concatenate([np.zeros((len(kk), 1)), np.cumsum(kk, 1)], 1)
            a.plot(ks.mean(0) / b0, f.mean(0), color=COL[m], lw=2, marker="o", ms=3,
                   label=f"{NAME[m]}: {look['arms'][m]['ret']:+.3f}")
        a.set_xlabel("labels added (units of the even per-cycle budget)")
        if j == 0:
            a.set_ylabel("simulator F1 on R (mean of 32 paired episodes)")
        a.set_title(f"{title}: evaluation (return in legend)", loc="left", fontsize=10)
        a.legend(frameon=False, fontsize=7.5, loc="lower right")
        a.grid(axis="y", color="#e5e5e5")
    fig.suptitle("Group C stage 2 · simulator only (64 px, small U-Net) · descriptive, not a reading of the real loop",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(png, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
