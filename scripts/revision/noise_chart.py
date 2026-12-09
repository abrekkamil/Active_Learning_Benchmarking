#!/usr/bin/env python3
"""Chart for the cross-cluster noise check (descriptive). Dark surface."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results/revision_noise"
d = json.load(open(f"{B}/noise_check_v2.json"))
S, T1, T2, G = "#191919", "#efefef", "#9c9c9c", "#333333"
col = {"original NCC": "#338ced", "repeat NCC": "#e76624", "Hamilton8": "#00a888"}
lab = {"original NCC": "first run (NCC)", "repeat NCC": "repeat (NCC)", "Hamilton8": "repeat (Hamilton8)"}
fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, facecolor=S)
for ax, arm in zip(axs, ("random", "fixed_rl")):
    ax.set_facecolor(S)
    for k, v in d[arm].items():
        c = v["curve"]; ax.plot(range(len(c)), c, color=col[k], lw=2, marker="o", ms=5, label=f"{lab[k]}: final {v['final_f1']:.3f}")
    ax.set_title(f"DeepCrack, {arm}, seed 42", color=T1, fontsize=11, loc="left")
    ax.set_xlabel("cycle", color=T2); ax.set_xticks(range(9)); ax.set_xlim(-0.3, 8.3)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for t in leg.get_texts(): t.set_color(T1)
    ax.grid(axis="y", color=G, lw=0.8); ax.tick_params(colors=T2)
    for s in ax.spines.values(): s.set_visible(False)
axs[0].set_ylabel("test F1", color=T2); axs[0].set_ylim(0, 0.85)
fig.suptitle("Same config run three times: the cluster changes F1 no more than a repeat on the same cluster",
             color=T1, fontsize=11, x=0.01, ha="left")
fig.tight_layout(); fig.savefig(f"{B}/noise_check_v2.png", dpi=150, facecolor=S)
print("saved")
