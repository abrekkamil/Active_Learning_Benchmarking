#!/usr/bin/env python3
"""Chart for the drops diagnosis (exploratory). Dark surface."""
import glob, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_diag"
R = [json.load(open(f)) for f in sorted(glob.glob(f"{B}/diag_*.json"))]
S, T1, T2, G = "#191919", "#efefef", "#9c9c9c", "#333333"
cols = ["#338ced", "#e76624", "#00a888"]
fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True, facecolor=S)
panels = [("reported_test", "As reported now (weights after the last step)"),
          ("ema_test", "Moving average of the weights"),
          ("bnfix_test", "Same weights, BatchNorm statistics recomputed")]
for ax, (key, title) in zip(axs, panels):
    ax.set_facecolor(S)
    for i, r in enumerate(R):
        cy = [c["cycle"] for c in r["cycles"]][1:]; f = [c[key]["f1"] for c in r["cycles"]][1:]
        ax.plot(cy, f, color=cols[i], lw=2, marker="o", ms=5, label=f"repeat {i+1}: final {f[-1]:.3f}")
    ax.set_title(title, color=T1, fontsize=10.5, loc="left")
    ax.set_xlabel("cycle", color=T2); ax.set_xticks(range(1, 9))
    ax.grid(axis="y", color=G, lw=0.8); ax.tick_params(colors=T2)
    for s in ax.spines.values(): s.set_visible(False)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for t in leg.get_texts(): t.set_color(T1)
axs[0].set_ylabel("test F1", color=T2); axs[0].set_ylim(0, 0.85)
fig.suptitle("DeepCrack random, seed 42, 3 repeats with the same images: recomputing BatchNorm statistics removes the drops",
             color=T1, fontsize=11, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{B}/diag_drops.png", dpi=150, facecolor=S); print("saved")
