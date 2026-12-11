#!/usr/bin/env python3
"""Group C stage 2: train pi_B (budget/stop) and pi_S (image choice) in the simulator, then a descriptive
simulator evaluation of the four arms (EF, ES, BF, BS) with the frozen final policies.

Pre-registration revision/2026-12-11_preregistration_groupC.md + addendum A.

  python scripts/revision/groupc_train.py --cache <dir>/<dataset>_64.npz --dataset <name> --out <dir> \
      [--updates 20 --episodes 64 --workers 16 --threads 2 --warmup W --steps S --eval-episodes 32]
  --smoke: 2 updates x 4 episodes (timing and a first look at the F1_R curve), then 4 eval episodes per arm.
Writes <out>/log.jsonl (one line per update), pi_B.pt / pi_S.pt (after the last update; also per update in
<out>/updates/), eval.json. Never overwrites an existing <out>.
"""
import argparse
import json
import os
import sys
import time

# Hamilton8 sets OMP_PROC_BIND/OMP_PLACES: the OpenMP runtime then pins the parent to one core and every forked
# worker inherits that mask (11 Dec: all 16 workers ran on core 0). Record the job's CPUs before torch loads
# and give them back to each worker.
_ALLOWED = sorted(os.sched_getaffinity(0))
for _v in ("OMP_PROC_BIND", "OMP_PLACES"):
    os.environ.pop(_v, None)

import numpy as np
import torch
import torch.multiprocessing as mp

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from src.groupc import sim  # noqa: E402

# real runs' first-set size and even per-cycle budget, as fractions of the pool (addendum A3)
FRAC = {"deepcrack": (45, 6, 250), "crackseg9k_pg": (361, 144, 7224), "omnicrack30k": (698, 279, 13963)}

_DATA = None


def _init(path, threads):
    global _DATA
    os.sched_setaffinity(0, _ALLOWED)
    torch.set_num_threads(threads)
    z = np.load(path)
    _DATA = {k: torch.from_numpy(z[k]) for k in ("pool_x", "pool_y", "r_x", "r_y")}


def _run(args):
    pb_sd, ps_sd, cfg, seed, mode = args[:5]
    act = args[5] if len(args) > 5 else "sample"      # addendum B
    pb, ps = sim.PolicyB(), sim.PolicyS()
    pb.load_state_dict(pb_sd); ps.load_state_dict(ps_sd)
    t0 = time.time()
    rec = sim.episode(_DATA, pb, ps, cfg, seed, mode, act=act)
    rec["secs"] = time.time() - t0
    rec["mode"] = mode
    rec["act"] = act
    rec["ncpu"] = len(os.sched_getaffinity(0))
    return rec


def summary(recs):
    acts = [a for r in recs for a, k in zip(r["aB"], r["k"])]
    return dict(
        ret=float(np.mean([r["ret"] for r in recs])),
        f1R_end=float(np.mean([r["f1R"][-1] for r in recs])),
        f1R_start=float(np.mean([r["f1R"][0] for r in recs])),
        used_frac=float(np.mean([r["used"] / (8 * r["b0"]) for r in recs])),
        stop_rate=float(np.mean([r["stop_cycle"] is not None for r in recs])),
        stop_cycles=[r["stop_cycle"] for r in recs],
        action_counts=[int(sum(1 for a in acts if a == i)) for i in range(len(sim.ACTIONS))],
        secs=float(np.mean([r["secs"] for r in recs])),
        ncpu_min=int(min(r["ncpu"] for r in recs)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dataset", required=True, choices=list(FRAC))
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--eval-episodes", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--warmup", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--subpool", type=int, default=2000)
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.updates, a.episodes, a.eval_episodes = 2, 4, 4
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    os.makedirs(os.path.join(a.out, "updates"))
    n0, b0, n = FRAC[a.dataset]
    cfg = dict(subpool=a.subpool, init_frac=n0 / n, b0_frac=b0 / n, width=a.width, warmup=a.warmup,
               steps=a.steps, lam=a.lam)
    if len(_ALLOWED) < a.workers * a.threads:
        raise SystemExit(f"only {len(_ALLOWED)} CPUs allowed for {a.workers} workers x {a.threads} threads")
    json.dump(dict(vars(a), cfg=cfg, actions=sim.ACTIONS, allowed_cpus=len(_ALLOWED)), open(os.path.join(a.out, "run.json"), "w"), indent=1)
    torch.manual_seed(a.seed)
    L = sim.Learner()
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.cache, a.threads)) as pool:
        for u in range(a.updates):
            t0 = time.time()
            seeds = [a.seed * 10**6 + u * 1000 + e for e in range(a.episodes)]
            jobs = [(L.pb.state_dict(), L.ps.state_dict(), cfg, s, "BS") for s in seeds]
            recs = pool.map(_run, jobs)
            loss = L.update(recs)
            line = dict(update=u, loss=loss, wall=time.time() - t0, **summary(recs))
            with open(os.path.join(a.out, "log.jsonl"), "a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps({k: v for k, v in line.items() if k != "stop_cycles"}), flush=True)
            torch.save(L.pb.state_dict(), os.path.join(a.out, "updates", f"pi_B_u{u:02d}.pt"))
            torch.save(L.ps.state_dict(), os.path.join(a.out, "updates", f"pi_S_u{u:02d}.pt"))
        torch.save(L.pb.state_dict(), os.path.join(a.out, "pi_B.pt"))
        torch.save(L.ps.state_dict(), os.path.join(a.out, "pi_S.pt"))
        # descriptive simulator evaluation: same seeds for every arm (paired)
        ev = {}
        seeds = [10**8 + a.seed * 1000 + e for e in range(a.eval_episodes)]
        for mode in ("EF", "ES", "BF", "BS"):
            recs = pool.map(_run, [(L.pb.state_dict(), L.ps.state_dict(), cfg, s, mode) for s in seeds])
            ev[mode] = dict(summary(recs), rets=[r["ret"] for r in recs], f1R=[r["f1R"] for r in recs],
                            k=[r["k"] for r in recs])
            print(mode, json.dumps({k: v for k, v in ev[mode].items() if k in ("ret", "f1R_end", "used_frac",
                                                                                 "stop_rate", "secs")}), flush=True)
        json.dump(ev, open(os.path.join(a.out, "eval.json"), "w"))


if __name__ == "__main__":
    main()
