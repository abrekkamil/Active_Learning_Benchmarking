"""PNG versions of the four charts in meeting_walkthrough_2026-12-11.html.

Same numbers as the page (Group A read, dyn_rl budget check, Hamilton8 queue at 11 Dec 09:20).
Run: ~/flower-env/bin/python -I make_walkthrough_charts.py  -> charts/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent / "charts"
OUT.mkdir(exist_ok=True)

INK, MUTE, RULE = "#121417", "#5b6170", "#e2e5ea"
BLUE, GREEN, AMBER, RED, GREY = "#0a5cff", "#00874c", "#d99100", "#d4201a", "#9aa0ab"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": MUTE, "ytick.color": INK,
                     "axes.edgecolor": RULE, "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


# 1. Route map --------------------------------------------------------------
stations = [("Old setup\nchecked", "4 problems found", "done"),
            ("Problems\nfixed", "splits, BatchNorm,\nequal steps", "done"),
            ("Group A", "pipeline test,\n1 seed, done", "done"),
            ("Group B", "the claims,\n3 seeds, running", "now"),
            ("B6 analysis", "thin cracks, cost,\nper image", "todo"),
            ("Reword and\nresubmit", "all claims\nin one pass", "todo")]
col = {"done": GREEN, "now": BLUE, "todo": GREY}
fig, ax = plt.subplots(figsize=(12, 3.4))
n = len(stations)
for i in range(n - 1):
    c = col[stations[i + 1][2]] if stations[i + 1][2] != "done" else GREEN
    c = GREEN if i < 2 else (BLUE if i == 2 else GREY)
    ax.plot([i, i + 1], [0, 0], color=c, lw=9, solid_capstyle="round", zorder=1)
for i, (name, sub, st) in enumerate(stations):
    ax.scatter(i, 0, s=900, color="white", edgecolor=col[st], linewidth=6, zorder=3)
    if st == "now":
        ax.scatter(i, 0, s=2300, color=BLUE, alpha=0.15, zorder=2, linewidth=0)
    ax.text(i, -0.32, name, ha="center", va="top", fontsize=14, fontweight="bold")
    ax.text(i, -0.78, sub, ha="center", va="top", fontsize=11.5, color=MUTE)
ax.set_title("Where the revision stands: Group B is running", loc="left", fontsize=18,
             fontweight="bold", pad=14)
ax.text(0, 0.42, "green: done   blue: running now   grey: still to come", fontsize=11.5, color=MUTE)
ax.set_xlim(-0.6, n - 0.4)
ax.set_ylim(-1.45, 0.6)
ax.axis("off")
save(fig, "1_route_map.png")

# 2. Dynamic RL budget ------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 2.9))
ax.add_patch(Rectangle((0.5, 0.2), 1.0, 0.6, color="#f4f6f9", ec=RULE, lw=1))
ax.add_patch(Rectangle((1.00, 0.2), 0.04, 0.6, color=BLUE))
ax.plot([1, 1], [0.08, 0.92], color=INK, lw=2)
ax.annotate("used: 1.00 to 1.04 on all three datasets\n(DeepCrack: exactly 6 images every cycle)",
            xy=(1.04, 0.5), xytext=(1.12, 0.5), va="center", fontsize=12.5,
            arrowprops=dict(arrowstyle="-", color=INK, lw=1))
ax.text(0.52, 0.5, "allowed range", va="center", fontsize=12.5, color=MUTE)
ax.set_xlim(0.5, 1.5)
ax.set_ylim(0, 1)
ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
ax.set_xticklabels(["0.5", "0.75", "1.0\neven split", "1.25", "1.5"])
ax.set_yticks([])
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.set_xlabel("budget scale per cycle")
ax.set_title("Dynamic RL's budget never moved from the even split", loc="left",
             fontsize=17, fontweight="bold", pad=12)
save(fig, "2_dynamic_rl_budget.png")

# 3. Group A dot chart ------------------------------------------------------
ds = ["DeepCrack", "CrackSeg9k (photo split)", "OmniCrack30k"]
A = [("Dynamic RL", "rl", [.751, .592, .358]),
     ("Static RL", "rl", [.750, .612, .460]),
     ("Scheduled selector", "", [.732, .557, .446]),
     ("Entropy", "", [.707, .551, .446]),
     ("Random", "", [.765, .577, .400]),
     ("Random from filtered pool", "", [.688, .616, .374]),
     ("All labels (4.3x steps)", "full", [.728, .508, .405])]
fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True)
ys = list(range(len(A)))[::-1]
for j, ax in enumerate(axes):
    if j == 0:
        ax.axvspan(0.62, 0.76, color=AMBER, alpha=0.22, lw=0)
        ax.text(0.69, -0.75, "range of 3 repeats\nof one method", ha="center", va="center",
                fontsize=10.5, color=INK)
    for y, (name, kind, v) in zip(ys, A):
        x = v[j]
        if kind == "full":
            ax.scatter(x, y, s=110, facecolor="white", edgecolor=INK, linewidth=2.2, zorder=3)
        else:
            ax.scatter(x, y, s=110, color=BLUE if kind == "rl" else GREY, zorder=3,
                       edgecolor="white", linewidth=1.5)
        ax.text(x + 0.012, y + 0.18, f"{x:.2f}", fontsize=10.5, color=MUTE)
        ax.axhline(y, color=RULE, lw=0.8, zorder=0)
    lo, hi = (0.6, 0.8) if j == 0 else ((0.48, 0.66) if j == 1 else (0.33, 0.49))
    ax.set_xlim(lo, hi)
    ax.set_title(ds[j], fontsize=13.5, loc="left")
    ax.tick_params(axis="y", length=0)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("final test F1")
axes[0].set_yticks(ys)
axes[0].set_yticklabels([a[0] for a in A])
axes[0].set_ylim(-1.2, len(A) - 0.4)
fig.suptitle("Group A: one seed, no ranking between methods", x=0.01, ha="left",
             fontsize=18, fontweight="bold")
fig.text(0.01, 0.905, "Final test F1 after 8 cycles, seed 42, before the BatchNorm fix. "
         "Blue: RL methods. Open circle: all labels. Each panel has its own scale.",
         fontsize=11.5, color=MUTE)
fig.tight_layout(rect=(0, 0, 1, 0.9))
save(fig, "3_groupA_dots.png")

# 4. Group B timeline -------------------------------------------------------
# hours from 10 Dec 18:00; queued bars are Slurm's worst-case windows
G = [("B1 seed 42", "all 3 datasets done", [("done", .8, 5.77)]),
     ("B1 seeds 123, 2026", "6 jobs", [("q", 21.47, 45.5)]),
     ("B4", "3 jobs", [("q", 45.5, 54.5)]),
     ("B2", "9 jobs", [("q", 54.5, 92)]),
     ("B5 test run", "then 12 jobs", [("q", 92, 92.25)]),
     ("Rerun", "2 OmniCrack30k seed-42 runs", [("q", 92.33, 93.58)]),
     ("B6", "after B1, B3 and the rerun", [("q", 93.58, 95.58)])]
fig, ax = plt.subplots(figsize=(13, 5.4))
for i, (name, sub, bars) in enumerate(G):
    y = len(G) - 1 - i
    ax.add_patch(Rectangle((0, y - 0.33), 102, 0.66, color="#f4f6f9", lw=0))
    for kind, a, b in bars:
        if kind == "q":
            ax.add_patch(Rectangle((a, y - 0.25), max(b - a, 0.6), 0.5, facecolor="white",
                                   edgecolor=AMBER, hatch="////", lw=1.5))
        else:
            ax.add_patch(Rectangle((a, y - 0.25), b - a, 0.5, color=GREEN if kind == "done" else BLUE))
ax.axvline(15.33, color=RED, lw=2)
ax.text(16.5, len(G) - 1, "red line: status check, 11 Dec 09:20", color=RED, fontsize=11, va="center")
ax.set_yticks([len(G) - 1 - i for i in range(len(G))])
ax.set_yticklabels([f"{n}\n{s}" for n, s, _ in G], fontsize=11.5)
ax.set_xticks([0, 6, 30, 54, 78, 102])
ax.set_xticklabels(["", "11 Dec", "12 Dec", "13 Dec", "14 Dec", "15 Dec"])
ax.set_xlabel("axis starts 10 Dec 18:00; each date mark is midnight", color=MUTE, fontsize=11)
ax.set_xlim(0, 102)
ax.set_ylim(-0.6, len(G) - 0.4)
ax.tick_params(axis="y", length=0)
for s in ("left", "right", "top"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color=RULE, lw=0.8)
ax.set_axisbelow(True)
ax.set_title("Group B: seed 42 done on all three datasets;\none check failed, and the cause is fixed", loc="left",
             fontsize=17, fontweight="bold", pad=26)
ax.text(0, len(G) - 0.1, "green: done   blue: running   hatched amber: queued (Slurm's worst-case window; "
        "the queue has run ahead of it so far)", fontsize=11, color=MUTE)
save(fig, "4_groupB_timeline.png")
print(sorted(p.name for p in OUT.glob("*.png")))
