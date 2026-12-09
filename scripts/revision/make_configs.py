#!/usr/bin/env python3
"""Write the CACAIE-revision configs (Dec 2026) into config/revision/.

One YAML per dataset x arm x seed. Shared protocol (every arm):
  - R (reward / selection set) = `val_count` images from train/, fixed seed 12345,
    the same for every arm and seed; charged to the label budget in the reading.
  - test = the official test set, scored once per cycle for the curves only.
  - fixed optimiser steps: warm-up = 3 epochs of the initial set; each AL cycle =
    10 epochs at the mean labelled size over cycles 1-8 (the old epoch schedule's
    average), identical for every arm.
  - the reported model = the model at the end of the last cycle (ckpt_rule: last).
  - initial labelled set: simple_diversity (deterministic; the same for all arms).

Arms:
  dyn_rl       dynamic-budget RL (policy picks images and budget; total capped)
  fixed_rl     fixed-budget RL (policy picks images)
  entropy      mean pixel entropy, top-k
  random       uniform from the whole unlabelled pool
  rand_filt    RL entropy filter (top 40 %), then uniform pick, fixed budget
  sched        RL entropy filter, then uniform pick, budgets copied from dyn_rl
               of the same seed (written later by make_sched_config.py)
  full         every pool image, no AL (reference)

Usage: python scripts/revision/make_configs.py [--seeds 42] [--smoke]
"""
import argparse
import math
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOME = os.path.expanduser("~")
# cluster paths (NCC by default; the Hamilton8 job exports its own)
DATA = os.environ.get("ALB_DATASETS", f"{HOME}/Datasets")
MANI = os.environ.get("ALB_MANIFESTS", f"{HOME}/Code/Federated_Learning/manifests")

DATASETS = {
    # pool = train images after R is taken out
    "deepcrack": dict(dataset_type="deepcrack", data_dir=f"{DATA}/DeepCrack",
                      val_count=50, pool=300 - 50, initial=45, query=6, full_epochs=100),
    "crackseg9k": dict(dataset_type="crackseg9k", data_dir=f"{DATA}/crackseg9k_disk",
                       val_count=100, pool=7332 - 100, initial=0.05, query=0.02, full_epochs=50),
    # photo-grouped split (addendum A, 9 Dec): pre-split folders; pool size from its split.json
    "crackseg9k_pg": dict(dataset_type="crackseg9k", data_dir=f"{DATA}/crackseg9k_photosplit_20261209",
                          val_source="dir", val_count=0, pool=None, initial=0.05, query=0.02, full_epochs=50),
    "omnicrack30k": dict(dataset_type="omnicrack30k", data_dir="",
                         manifest_path=f"{MANI}/omnicrack30k_9kformat.csv",
                         image_cache_dir=f"{DATA}/OmniCrack30k_cache256",
                         val_count=100, pool=14063 - 100, initial=0.05, query=0.02, full_epochs=50),
}
_pg = os.path.join(DATASETS["crackseg9k_pg"]["data_dir"], "split.json")
if os.path.exists(_pg):
    import json as _json
    DATASETS["crackseg9k_pg"]["pool"] = _json.load(open(_pg))["sizes"]["pool"]
else:
    del DATASETS["crackseg9k_pg"]   # not drawn yet
AL_CYCLES = 8
BATCH = 8


def n_of(x, pool):
    return int(x * pool) if x <= 1 else int(x)


def steps(d):
    n0 = n_of(d["initial"], d["pool"])
    q = n_of(d["query"], d["pool"])
    mean_lab = n0 + q * (AL_CYCLES + 1) / 2.0
    warm = 3 * math.ceil(n0 / BATCH)
    per = 10 * math.ceil(mean_lab / BATCH)
    full = d["full_epochs"] * math.ceil(d["pool"] / BATCH)
    return warm, per, full, n0, q


def base(ds, d, arm, seed, out_root):
    warm, per, full, n0, q = steps(d)
    c = dict(
        experiment_name=f"rv_{ds}_{arm}_s{seed}",
        dataset=ds, dataset_type=d["dataset_type"], data_dir=d["data_dir"],
        num_classes=2, img_size=256, task="segmentation", seed=seed, use_cuda=True,
        model_name="unet", lr=0.001, batch_size=8, num_workers=4,
        # split
        val_source=d.get("val_source", "train"), val_fraction=0.0, val_count=d["val_count"], val_seed=12345,
        # AL schedule
        cold_start_strategy="simple_diversity", initial_labeled=d["initial"],
        al_cycles=AL_CYCLES, query_size=d["query"],
        initial_training_epoch=3, epochs_per_cycle=10,
        # revision protocol
        warmup_steps=warm, steps_per_cycle=per, ckpt_rule="last",
        eval_test_each_cycle=True, save_cycle_ckpts=False,
        results_dir=f"{out_root}/{ds}/", checkpoint_dir=f"{out_root}/checkpoints",
        use_wandb=False,
    )
    if d.get("manifest_path"):
        c["manifest_path"] = d["manifest_path"]
        c["image_cache_dir"] = d["image_cache_dir"]
    rl = dict(use_rl=True, query_strategy="rl_policy", oracle_epochs=5,
              policy_lr=0.0001, policy_hidden=256, entropy_beta=0.01, cost_lambda=0.1,
              candidate_ratio=0.4, rl_selector="policy")
    if arm == "dyn_rl":
        c.update(rl, dynamic_query_size=True, match_static_budget=True,
                 dyn_scale_min=0.5, dyn_scale_max=1.5)
    elif arm == "fixed_rl":
        c.update(rl, dynamic_query_size=False)
    elif arm == "rand_filt":
        c.update(rl, dynamic_query_size=False, rl_selector="random_in_candidates")
    elif arm == "sched":
        c.update(rl, dynamic_query_size=False, rl_selector="random_in_candidates",
                 budget_schedule=None)   # filled from dyn_rl by make_sched_config.py
    elif arm == "entropy":
        c.update(use_rl=False, query_strategy="uncertainty")
    elif arm == "random":
        c.update(use_rl=False, query_strategy="random")
    elif arm == "full":
        c.update(use_rl=False, query_strategy="random", cold_start_strategy="random",
                 initial_labeled=1.0, al_cycles=0, warmup_steps=full, steps_per_cycle=0)
    else:
        raise ValueError(arm)
    return c


ARMS = ["dyn_rl", "fixed_rl", "entropy", "random", "rand_filt", "sched", "full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny DeepCrack runs (2 cycles, 5 steps) into results/revision_smoke")
    args = ap.parse_args()

    if args.smoke:
        out_cfg = os.path.join(ROOT, "config/revision_smoke")
        out_root = os.path.join(ROOT, "results/revision_smoke")
    else:
        out_cfg = os.path.join(ROOT, "config/revision")
        out_root = os.path.join(ROOT, "results/revision_2026-12")
    os.makedirs(out_cfg, exist_ok=True)

    for ds in args.datasets:
        d = DATASETS[ds]
        warm, per, full, n0, q = steps(d)
        print(f"{ds}: pool {d['pool']}, R {d['val_count']}, initial {n0}, +{q}/cycle, "
              f"warm-up {warm} steps, {per} steps/cycle, full {full} steps")
        for seed in args.seeds:
            for arm in ARMS:
                if arm == "sched" and not args.smoke:
                    continue   # written by make_sched_config.py once dyn_rl of this seed is done
                c = base(ds, d, arm, seed, out_root)
                if args.smoke:
                    c.update(experiment_name=f"smoke_{ds}_{arm}_s{seed}", al_cycles=2,
                             warmup_steps=5, steps_per_cycle=5, oracle_epochs=1)
                    if arm == "full":
                        c.update(warmup_steps=5, al_cycles=0, steps_per_cycle=0)
                    if arm == "sched":
                        c["budget_schedule"] = [6, 6]
                path = os.path.join(out_cfg, f"{c['experiment_name']}.yaml")
                if os.path.exists(path) and not args.smoke:
                    raise SystemExit(f"refusing to overwrite {path}")
                with open(path, "w") as f:
                    yaml.safe_dump(c, f, sort_keys=False)
    print(f"configs in {out_cfg}")


if __name__ == "__main__":
    main()
