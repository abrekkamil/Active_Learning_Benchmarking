#!/usr/bin/env python3
"""Group C addendum B part 1: chart of greedy vs sampled (simulator, paired differences in return).
  python scripts/revision/groupc_act_chart.py results/revision_C/S2_act_ham results/revision_C/S2_act_ham/greedy_vs_sampled.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DS = [("deepcrack", "DeepCrack"), ("crackseg9k_pg", "CrackSeg9k"), ("omnicrack30k", "OmniCrack30k")]
ROWS = [("G1", "budget/stop: greedy − sampled"), ("G2", "both policies: greedy − sampled"),
        ("G3", "image choice: greedy − sampled"), ("BFs-EF", "sampled budget/stop − even"),
        ("BFg-EF", "greedy budget/stop − even")]
WCOL = {"higher": "#00b894", "lower": "#ec4647", "no clear difference": "#666666"}
ACT = ["stop", "0.5×", "1×", "1.5×", "2×"]


def main(root, png):
    if os.path.exists(png):
        raise SystemExit(f"refusing to overwrite {png}")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666"})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for j, (d, title) in enumerate(DS):
        r = json.load(open(os.path.join(root, d, "read.json")))
        a = ax[j]
        for i, (c, label) in enumerate(ROWS):
            v = r["contrasts"][c]
            y = len(ROWS) - 1 - i
            col = WCOL[v["word"]]
            a.plot(v["ci"], [y, y], color=col, lw=2.5, solid_capstyle="round")
            a.plot([v["mean"]], [y], "o", color=col, ms=8, mec="white", mew=2)
            a.text(max(v["ci"][1], v["mean"]) + 0.004, y, f"{v['mean']:+.3f}  {v['word']}", va="center",
                   fontsize=8, color="#191919")
        a.axvline(0, color="#191919", lw=1)
        a.set_yticks(range(len(ROWS)))
        a.set_yticklabels([lab for _, lab in ROWS][::-1])
        a.set_xlabel("paired difference in return (95 % interval)")
        g = r["movement"]["BF-greedy"]["action_share"]
        top = max(range(5), key=lambda k: g[k])
        a.set_title(f"{title}\ngreedy budget: always {ACT[top]} ({g[top]:.0%} of cycles)",
                    loc="left", fontsize=10)
        a.grid(axis="x", color="#e5e5e5")
        lo = min(min(r["contrasts"][c]["ci"][0] for c, _ in ROWS), 0)
        hi = max(max(r["contrasts"][c]["ci"][1] for c, _ in ROWS), 0)
        a.set_xlim(lo - 0.01, hi + 0.075)
    fig.suptitle("Group C addendum B part 1 · greedy vs sampled frozen policies · simulator only, descriptive",
                 x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.01, "Return = ΔF1 on R − 0.1 × labels / cap; 64 paired episodes per dataset. "
             "Green: higher; red: lower; grey: no clear difference. The greedy budget policy never stops.",
             fontsize=9, color="#191919")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(png, dpi=150)


if __name__ == "__main__":
    main(*sys.argv[1:3])
