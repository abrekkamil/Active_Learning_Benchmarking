#!/usr/bin/env python3
"""Group C stage 2: descriptive look at one dataset's simulator training (log.jsonl) and evaluation (eval.json).

Stage 2 is a simulator. Nothing here is a reading of the real loop; the pre-registered readings are stage 0, 1, 3.
  python scripts/revision/groupc_s2_look.py results/revision_C/S2_ham/<dataset> [--out <dir>]
Writes <out>/look.json and <out>/look.png (default <out> = the input folder + "_look"; never overwrites).
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ACT = ["stop", "0.5×", "1×", "1.5×", "2×"]
COL = {"EF": "#257de0", "ES": "#00b894", "BF": "#f47230", "BS": "#6a4ce2"}
NAME = {"EF": "even budget + filter choice", "ES": "even budget + learned choice",
        "BF": "learned budget/stop + filter choice", "BS": "both learned"}
LAM = 0.1


def pad(e):
    """Episodes that stop are shorter: after a stop, labels add 0 and F1 on R stays at its last value."""
    k = np.array([list(x) + [0] * (8 - len(x)) for x in e["k"]], float)
    f = np.array([list(x) + [x[-1]] * (9 - len(x)) for x in e["f1R"]], float)
    return k, f


def boot(d, n=2000, seed=20261211):
    r = np.random.default_rng(seed)
    m = [np.mean(r.choice(d, len(d))) for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or a.run.rstrip("/") + "_look"
    if os.path.exists(out):
        raise SystemExit(f"refusing to overwrite {out}")
    run = json.load(open(os.path.join(a.run, "run.json")))
    log = [json.loads(l) for l in open(os.path.join(a.run, "log.jsonl"))]
    ev = json.load(open(os.path.join(a.run, "eval.json")))
    b0 = None
    res = dict(dataset=run["dataset"], updates=len(log), note="simulator only; descriptive", arms={}, paired={})
    for m, e in ev.items():
        k = np.array([sum(x) for x in e["k"]])
        f_end = np.array([f[-1] for f in e["f1R"]])
        f_start = np.array([f[0] for f in e["f1R"]])
        res["arms"][m] = dict(ret=float(np.mean(e["rets"])), f1R_end=float(f_end.mean()),
                              gain=float((f_end - f_start).mean()), used_frac=e["used_frac"],
                              stop_rate=e["stop_rate"], labels=float(k.mean()), n=len(k))
        if m == "EF":
            b0 = int(e["k"][0][0])
    for x, y in (("BF", "EF"), ("ES", "EF"), ("BS", "EF"), ("BS", "BF")):
        d = np.array(ev[x]["rets"]) - np.array(ev[y]["rets"])
        df = np.array([f[-1] for f in ev[x]["f1R"]]) - np.array([f[-1] for f in ev[y]["f1R"]])
        res["paired"][f"{x}-{y}"] = dict(ret=float(d.mean()), ret_ci=boot(d), f1R_end=float(df.mean()),
                                         f1R_ci=boot(df), better=int((d > 0).sum()), n=len(d))
    first, last = log[0], log[-1]
    res["training"] = dict(ret_first=first["ret"], ret_last=last["ret"],
                           ret_last5=float(np.mean([l["ret"] for l in log[-5:]])),
                           used_first=first["used_frac"], used_last5=float(np.mean([l["used_frac"] for l in log[-5:]])),
                           stop_last5=float(np.mean([l["stop_rate"] for l in log[-5:]])),
                           actions_first=first["action_counts"], actions_last=last["action_counts"],
                           ncpu_min=min(l.get("ncpu_min", 0) for l in log))
    os.makedirs(out)
    json.dump(res, open(os.path.join(out, "look.json"), "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919"})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    u = [l["update"] + 1 for l in log]
    ax[0].plot(u, [l["ret"] for l in log], color="#6a4ce2", lw=2, marker="o", ms=4)
    ax[0].axhline(res["arms"]["EF"]["ret"], color="#257de0", lw=1.5, ls="--")
    ax[0].text(u[-1], res["arms"]["EF"]["ret"], "even budget\n(evaluation)", color="#191919",
               va="bottom", ha="right", fontsize=8)
    ax[0].set_xlabel("policy update"); ax[0].set_ylabel("episode return  (ΔF1 on R − 0.1 × labels/cap)")
    ax[0].set_title("Training: return per update", loc="left")
    ax[0].grid(axis="y", color="#e5e5e5")
    cnt = np.array([l["action_counts"] for l in log], float)
    share = cnt / cnt.sum(1, keepdims=True)
    acol = ["#191919", "#f2a600", "#257de0", "#00b894", "#ee7fac"]
    for i in range(5):
        ax[1].plot(u, share[:, i], color=acol[i], lw=2, label=ACT[i])
    ax[1].set_xlabel("policy update"); ax[1].set_ylabel("share of budget decisions")
    ax[1].set_title("Training: what the budget policy chose", loc="left")
    ax[1].legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax[1].grid(axis="y", color="#e5e5e5")
    for m in ("EF", "ES", "BF", "BS"):
        e = ev[m]
        kk, f = pad(e)
        ks = np.concatenate([np.zeros((len(kk), 1)), np.cumsum(kk, 1)], 1)
        ax[2].plot(ks.mean(0) / b0, f.mean(0), color=COL[m], lw=2, marker="o", ms=4,
                   label=f"{NAME[m]}: return {res['arms'][m]['ret']:+.3f}")
    ax[2].set_xlabel("labels added, in units of the even per-cycle budget b0")
    ax[2].set_ylabel("simulator F1 on R (mean of 32 episodes)")
    ax[2].set_title("Evaluation: frozen policies, paired episodes", loc="left")
    ax[2].legend(frameon=False, fontsize=8, loc="lower right")
    ax[2].grid(axis="y", color="#e5e5e5")
    fig.suptitle(f"Group C stage 2 · {run['dataset']} · simulator only (64 px, small U-Net), descriptive",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "look.png"), dpi=150)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
