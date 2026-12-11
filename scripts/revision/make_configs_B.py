#!/usr/bin/env python3
"""Write the Group B configs (revision/2026-12-09_preregistration_groupB*.md) into config/revision_B/.

Same protocol as Group A (make_configs.py `base`) plus, for every run:
  bn_recompute: true (addendum B), save_test_per_image: true, prefix rvB.
Stages:
  B1  3 datasets x seeds 42/123/2026 x arms dyn_rl fixed_rl entropy random rand_filt full
      (+ sched, written by make_sched_config.py --group B once dyn_rl of that seed is done);
      save_cycle_ckpts: true (for B6).
  B2  R = 25/50/100/200 (DeepCrack 25 and 50) x fixed_rl dyn_rl x 3 seeds, with a pool that is
      the same for every R size (val_reserve; CrackSeg9k: the _R<k> folders of make_cs_rsizes.py).
      DeepCrack's largest R is its default (50), so its R = 50 runs are B1's and are not written.
  B3  coreset x 3 datasets x 3 seeds (B1 settings), save_cycle_ckpts: true.
  B4  CrackSeg9k photo split, oracle_epochs 2 and 15, fixed_rl dyn_rl x 3 seeds.
  B5  (addendum C) controlled redundancy: CrackSeg9k pools of 1,288 images with m = 1/2/4/8 versions per
      original (make_cs_redundancy.py), arms random entropy fixed_rl rand_filt coreset full x 3 seeds.
  B5smoke  L8, seed 42, random + coreset, 2 cycles x 5 steps (results/revision_B/B5smoke).
Results go to results/revision_B/<stage>/<dataset>/. Never overwrites a config.

Usage: python scripts/revision/make_configs_B.py [--stages B1 B2 B3 B4]
"""
import argparse
import copy
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_configs import DATA, DATASETS, ROOT, base, steps  # noqa: E402

SEEDS = [42, 123, 2026]
B_DATASETS = ["deepcrack", "crackseg9k_pg", "omnicrack30k"]
B1_ARMS = ["dyn_rl", "fixed_rl", "entropy", "random", "rand_filt", "full"]   # sched: make_sched_config.py
B5_ARMS = ["random", "entropy", "fixed_rl", "rand_filt", "coreset", "full"]
OUT_CFG = os.path.join(ROOT, "config/revision_B")
OUT_RES = os.path.join(ROOT, "results/revision_B")


def groupB(c, stage, name, ckpts):
    c = dict(c)
    c["experiment_name"] = name
    c["results_dir"] = f"{OUT_RES}/{stage}/{c['dataset']}/"
    c["checkpoint_dir"] = f"{OUT_RES}/{stage}/checkpoints"
    c.update(bn_recompute=True, save_test_per_image=True, save_cycle_ckpts=bool(ckpts))
    c["initial_set_dir"] = "results/revision_B/initial_sets"   # addendum E (11 Dec): one shared first set per pool
    return c


def b1_config(ds, arm, seed):
    c = base(ds, DATASETS[ds], arm, seed, OUT_RES)
    return groupB(c, "B1", f"rvB_{ds}_{arm}_s{seed}", ckpts=True)


def b2_dataset(ds, k):
    """Dataset entry with R = k and the pool fixed across R sizes."""
    d = copy.deepcopy(DATASETS[ds])
    if ds == "crackseg9k_pg":
        d["data_dir"] = f"{DATA}/crackseg9k_photosplit_20261209_R{k}"
        d["pool"] = 7126                     # make_cs_rsizes.py: same pool for every R size
        extra = {}
    elif ds == "omnicrack30k":
        d["val_count"] = k
        d["pool"] = 14063 - 200
        extra = dict(val_reserve=200)
    elif ds == "deepcrack":
        d["val_count"] = k
        d["pool"] = 300 - 50
        extra = dict(val_reserve=50)
    return d, extra


def write(c, stage):
    os.makedirs(os.path.join(OUT_CFG, stage), exist_ok=True)
    path = os.path.join(OUT_CFG, stage, f"{c['experiment_name']}.yaml")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    with open(path, "w") as f:
        yaml.safe_dump(c, f, sort_keys=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=["B1", "B2", "B3", "B4"])   # B5, B5smoke: name them
    args = ap.parse_args()
    n = {}
    if "B1" in args.stages:
        for ds in B_DATASETS:
            for seed in SEEDS:
                for arm in B1_ARMS:
                    write(b1_config(ds, arm, seed), "B1"); n["B1"] = n.get("B1", 0) + 1
    if "B2" in args.stages:
        for ds, sizes in (("deepcrack", [25]), ("crackseg9k_pg", [25, 50, 100, 200]),
                          ("omnicrack30k", [25, 50, 100, 200])):
            for k in sizes:
                d, extra = b2_dataset(ds, k)
                for seed in SEEDS:
                    for arm in ("fixed_rl", "dyn_rl"):
                        c = base(ds, d, arm, seed, OUT_RES)
                        c.update(extra)
                        write(groupB(c, "B2", f"rvB2_{ds}_R{k}_{arm}_s{seed}", ckpts=False), "B2")
                        n["B2"] = n.get("B2", 0) + 1
    if "B3" in args.stages:
        for ds in B_DATASETS:
            for seed in SEEDS:
                c = base(ds, DATASETS[ds], "random", seed, OUT_RES)   # classical path, then switch
                c["query_strategy"] = "coreset"
                write(groupB(c, "B3", f"rvB_{ds}_coreset_s{seed}", ckpts=True), "B3")
                n["B3"] = n.get("B3", 0) + 1
    if "B4" in args.stages:
        ds = "crackseg9k_pg"
        for oe in (2, 15):
            for seed in SEEDS:
                for arm in ("fixed_rl", "dyn_rl"):
                    c = base(ds, DATASETS[ds], arm, seed, OUT_RES)
                    c["oracle_epochs"] = oe
                    write(groupB(c, "B4", f"rvB4_{ds}_oe{oe}_{arm}_s{seed}", ckpts=False), "B4")
                    n["B4"] = n.get("B4", 0) + 1
    for st in ("B5", "B5smoke"):
        if st not in args.stages:
            continue
        ds = "crackseg9k_pg"
        for m in (1, 2, 4, 8) if st == "B5" else (8,):
            d = copy.deepcopy(DATASETS[ds])
            d["data_dir"] = f"{DATA}/crackseg9k_redund_20261210_m{m}"
            d["pool"] = 1288
            for seed in SEEDS if st == "B5" else (42,):
                for arm in B5_ARMS if st == "B5" else ("random", "coreset"):
                    c = base(ds, d, "random" if arm == "coreset" else arm, seed, OUT_RES)
                    if arm == "coreset":
                        c["query_strategy"] = "coreset"
                    if st == "B5smoke":
                        c.update(al_cycles=2, warmup_steps=5, steps_per_cycle=5)
                    pfx = "rvB5" if st == "B5" else "rvB5smoke"
                    write(groupB(c, st, f"{pfx}_{ds}_m{m}_{arm}_s{seed}", ckpts=False), st)
                    n[st] = n.get(st, 0) + 1
        warm, per, full, n0, q = steps(d)
        print(f"{st}: pool {d['pool']}, initial {n0}, +{q}/cycle, {warm}/{per}/{full} steps")
    for ds in B_DATASETS:
        warm, per, full, n0, q = steps(DATASETS[ds])
        print(f"{ds}: B1 pool {DATASETS[ds]['pool']}, initial {n0}, +{q}/cycle, {warm}/{per}/{full} steps")
    print("written:", n, "->", OUT_CFG)


if __name__ == "__main__":
    main()
