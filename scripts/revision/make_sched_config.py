#!/usr/bin/env python3
"""Write the scheduled-selector config for one dataset and seed from the finished
dyn_rl run of the same dataset and seed: its per-cycle budgets become the schedule.

Usage: python scripts/revision/make_sched_config.py --dataset crackseg9k --seed 42
"""
import argparse
import glob
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_configs import DATASETS, ROOT, base  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_root = os.path.join(ROOT, "results/revision_2026-12")
    pat = os.path.join(out_root, args.dataset, "*", f"rv_{args.dataset}_dyn_rl_s{args.seed}_*.json")
    hits = sorted(glob.glob(pat))
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one dyn_rl result, found {len(hits)}: {pat}")
    h = json.load(open(hits[0]))["history"]
    if "final_test_metrics" not in h:
        raise SystemExit(f"dyn_rl run not finished: {hits[0]}")
    sched = [int(b) for b in h["cycle_budget"]]
    c = base(args.dataset, DATASETS[args.dataset], "sched", args.seed, out_root)
    c["budget_schedule"] = sched
    c["schedule_source"] = os.path.relpath(hits[0], ROOT)
    path = os.path.join(ROOT, "config/revision", f"{c['experiment_name']}.yaml")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    with open(path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)
    print(f"{path}: schedule {sched} (sum {sum(sched)}) from {hits[0]}")


if __name__ == "__main__":
    main()
