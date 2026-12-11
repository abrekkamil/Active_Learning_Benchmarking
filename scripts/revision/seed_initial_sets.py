#!/usr/bin/env python3
"""Addendum E: write the shared first-set file from a finished run that passed V1 (never overwrites).

  python scripts/revision/seed_initial_sets.py --config <mapped yaml of the finished run> --result <its result json> \
      --dir results/revision_B/initial_sets

Builds the training pool from the config (file list only, no images), checks the result's first set fits it,
and writes <dir>/<key>.json with the same key a later run computes (src/shared_first_set.py).
"""
import argparse
import json
import os
import sys
import types

import yaml

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from src.data_modules.factory import load_dataset  # noqa: E402
from src.shared_first_set import set_key  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--result", required=True)
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    c = types.SimpleNamespace(**yaml.safe_load(open(a.config)))
    h = json.load(open(a.result))["history"]
    sel = [int(i) for s, i in h["initial_labeled"]]
    assert all(s == "train" for s, _ in h["initial_labeled"])
    train = load_dataset(c, "train")
    idx = list(range(len(train)))
    n = int(c.initial_labeled * len(idx)) if c.initial_labeled <= 1 else int(c.initial_labeled)
    if len(sel) != n or not set(sel) <= set(idx):
        raise SystemExit(f"result's first set ({len(sel)}) does not fit the pool ({len(idx)}, n={n})")
    key = set_key(train, c, c.cold_start_strategy, n, idx)
    os.makedirs(a.dir, exist_ok=True)
    path = os.path.join(a.dir, key + ".json")
    if os.path.exists(path):
        old = json.load(open(path))["indices"]
        print(f"exists: {path} ({'same set' if old == sel else 'DIFFERENT SET'})")
        return 0 if old == sel else 1
    rec = {"key": key, "strategy": c.cold_start_strategy, "n": n, "seed": c.seed, "dataset_type": c.dataset_type,
           "pool_size": len(idx), "experiment": f"seeded from {os.path.relpath(a.result, R)} (addendum E)",
           "indices": sel}
    with open(path, "x") as f:
        json.dump(rec, f)
    print(f"wrote {path} ({n} of {len(idx)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
