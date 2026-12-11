#!/usr/bin/env python3
"""Group C addendum B, part 1: greedy vs sampled frozen policies in the simulator.

  python scripts/revision/groupc_eval_act.py --cache <dir>/<dataset>_64.npz --run results/revision_C/S2/<dataset> \
      --out results/revision_C/S2_act/<dataset> [--episodes 64 --workers 16 --threads 2]
Loads pi_B.pt / pi_S.pt and the simulator settings (run.json) of a stage 2 run; nothing is trained.
Arms (paired: the same 64 episode seeds, 2e8 + e): EF, ES-sample, ES-greedy, BF-sample, BF-greedy, BS-sample, BS-greedy.
Writes <out>/eval_act.json and <out>/read.json (contrasts G1-G3 and vs EF, words, movement check). Never overwrites.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import groupc_train as T  # noqa: E402  (sets the CPU mask; see its header)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

ARMS = [("EF", "sample"), ("ES", "sample"), ("ES", "greedy"), ("BF", "sample"), ("BF", "greedy"),
        ("BS", "sample"), ("BS", "greedy")]
CONTRASTS = [("G1", "BF-greedy", "BF-sample"), ("G2", "BS-greedy", "BS-sample"), ("G3", "ES-greedy", "ES-sample"),
             ("BFg-EF", "BF-greedy", "EF-sample"), ("BSg-EF", "BS-greedy", "EF-sample"),
             ("BFs-EF", "BF-sample", "EF-sample"), ("BSs-EF", "BS-sample", "EF-sample")]


def boot_ci(d, n=2000, seed=20261211):
    r = np.random.default_rng(seed)
    m = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def word(ci):
    return "higher" if ci[0] > 0 else "lower" if ci[1] < 0 else "no clear difference"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    if len(T._ALLOWED) < a.workers * a.threads:
        raise SystemExit(f"only {len(T._ALLOWED)} CPUs allowed for {a.workers} workers x {a.threads} threads")
    run = json.load(open(os.path.join(a.run, "run.json")))
    cfg = run["cfg"]
    pb_sd = torch.load(os.path.join(a.run, "pi_B.pt"), map_location="cpu")
    ps_sd = torch.load(os.path.join(a.run, "pi_S.pt"), map_location="cpu")
    os.makedirs(a.out)
    json.dump(dict(vars(a), dataset=run["dataset"], cfg=cfg, allowed_cpus=len(T._ALLOWED), arms=ARMS),
              open(os.path.join(a.out, "run.json"), "w"), indent=1)
    seeds = [2 * 10**8 + e for e in range(a.episodes)]
    ev = {}
    with mp.get_context("fork").Pool(a.workers, initializer=T._init, initargs=(a.cache, a.threads)) as pool:
        for mode, act in ARMS:
            recs = pool.map(T._run, [(pb_sd, ps_sd, cfg, s, mode, act) for s in seeds])
            name = f"{mode}-{act}"
            ev[name] = dict(T.summary(recs), rets=[r["ret"] for r in recs], f1R=[r["f1R"] for r in recs],
                            k=[r["k"] for r in recs], aB=[r["aB"] for r in recs])
            print(name, json.dumps({k: ev[name][k] for k in ("ret", "f1R_end", "used_frac", "stop_rate", "secs",
                                                              "action_counts", "ncpu_min")}), flush=True)
    json.dump(ev, open(os.path.join(a.out, "eval_act.json"), "w"))
    read = dict(dataset=run["dataset"], note="simulator only; addendum B part 1", contrasts={}, movement={})
    for c, x, y in CONTRASTS:
        d = np.array(ev[x]["rets"]) - np.array(ev[y]["rets"])
        ci = boot_ci(d)
        read["contrasts"][c] = dict(a=x, b=y, mean=float(d.mean()), ci=ci, word=word(ci), positive=int((d > 0).sum()),
                                    n=len(d))
    for name in ("BF-greedy", "BS-greedy", "BF-sample", "BS-sample"):
        cnt = np.array(ev[name]["action_counts"], float)
        share = (cnt / cnt.sum()).tolist()
        read["movement"][name] = dict(action_share=share, stop_cycles=ev[name]["stop_cycles"],
                                      collapsed=bool(max(share) >= 0.95))
    json.dump(read, open(os.path.join(a.out, "read.json"), "w"), indent=1)
    print(json.dumps(read["contrasts"], indent=1))


if __name__ == "__main__":
    main()
