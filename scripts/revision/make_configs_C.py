#!/usr/bin/env python3
"""Write the Group C stage 1 configs (revision/2026-12-11_preregistration_groupC.md, section 2).

Stage S1 = schedule room: rand_filt (Group B settings, BN recompute, per-image counts, shared first set) with
three per-cycle budget schedules of the same total 8 x b0: even, front-loaded, back-loaded.
3 datasets x seeds 42/123/2026 x 3 schedules = 27 configs in config/revision_C/S1/. Never overwrites.

Stage S3 (--stage 3) = frozen stage 2 policies in the real loop (rl_selector: groupc, src/groupc/hook.py):
arms ES (even budget + pi_S), BF (pi_B + random in the shortlist), BS (both), BgF (greedy pi_B + random; addendum B).
E+F is stage 1's even arm. 3 datasets x 3 seeds x 4 arms = 36 configs in config/revision_C/S3/. Never overwrites.

Usage: python scripts/revision/make_configs_C.py [--print-schedules] [--stage 1|3]
"""
import argparse
import math
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_configs_B import B_DATASETS, SEEDS, b1_config  # noqa: E402
from make_configs import ROOT  # noqa: E402

B0 = {"deepcrack": 6, "crackseg9k_pg": 144, "omnicrack30k": 279}   # from the rand_filt logs
FRONT = [2, 1.5, 1.25, 1, 0.75, 0.75, 0.5, 0.25]
OUT_CFG = os.path.join(ROOT, "config/revision_C/S1")
OUT_RES = os.path.join(ROOT, "results/revision_C")


def schedule(kind, b0):
    """Largest-remainder rounding (ties: earliest cycle); total exactly 8 * b0."""
    if kind == "even":
        return [b0] * 8
    raw = [f * b0 for f in FRONT]
    out = [math.floor(x) for x in raw]
    left = 8 * b0 - sum(out)
    order = sorted(range(8), key=lambda i: (-(raw[i] - out[i]), i))
    for i in order[:left]:
        out[i] += 1
    assert sum(out) == 8 * b0 and min(out) > 0, out
    return out if kind == "front" else out[::-1]


def config(ds, kind, seed):
    c = b1_config(ds, "rand_filt", seed)
    c["experiment_name"] = f"rvC_{ds}_{kind}_s{seed}"
    c["results_dir"] = f"{OUT_RES}/S1/{ds}/"
    c["checkpoint_dir"] = f"{OUT_RES}/S1/checkpoints"
    c["save_cycle_ckpts"] = False
    c["initial_set_dir"] = "results/revision_C/initial_sets"
    if kind != "even":
        c["budget_schedule"] = schedule(kind, B0[ds])
        c["schedule_source"] = f"groupC S1 {kind}-loaded (pre-registration section 2)"
    return c


S3_ARMS = {"ES": ("even", "learned", "sample"), "BF": ("learned", "random", "sample"),
           "BS": ("learned", "learned", "sample"), "BgF": ("learned", "random", "greedy")}


def config_s3(ds, arm, seed):
    c = config(ds, "even", seed)
    budget, choice, act = S3_ARMS[arm]
    c["experiment_name"] = f"rvC3_{ds}_{arm}_s{seed}"
    c["results_dir"] = f"{OUT_RES}/S3/{ds}/"
    c["checkpoint_dir"] = f"{OUT_RES}/S3/checkpoints"
    c["rl_selector"] = "groupc"
    c["groupc_dir"] = f"{OUT_RES}/S2_ham/{ds}"
    c["groupc_budget"], c["groupc_choice"], c["groupc_act"] = budget, choice, act
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-schedules", action="store_true")
    ap.add_argument("--stage", type=int, default=1, choices=[1, 3])
    a = ap.parse_args()
    if a.stage == 3:
        out = os.path.join(ROOT, "config/revision_C/S3")
        os.makedirs(out, exist_ok=True)
        for ds in B_DATASETS:
            for seed in SEEDS:
                for arm in S3_ARMS:
                    c = config_s3(ds, arm, seed)
                    path = os.path.join(out, c["experiment_name"] + ".yaml")
                    if os.path.exists(path):
                        raise SystemExit(f"refusing to overwrite {path}")
                    with open(path, "w") as f:
                        yaml.safe_dump(c, f, sort_keys=False)
                    print(path)
        return
    if a.print_schedules:
        for ds in B_DATASETS:
            for k in ("even", "front", "back"):
                print(ds, k, schedule(k, B0[ds]))
        return
    os.makedirs(OUT_CFG, exist_ok=True)
    for ds in B_DATASETS:
        for seed in SEEDS:
            for kind in ("even", "front", "back"):
                c = config(ds, kind, seed)
                path = os.path.join(OUT_CFG, c["experiment_name"] + ".yaml")
                if os.path.exists(path):
                    raise SystemExit(f"refusing to overwrite {path}")
                with open(path, "w") as f:
                    yaml.safe_dump(c, f, sort_keys=False)
                print(path)


if __name__ == "__main__":
    main()
