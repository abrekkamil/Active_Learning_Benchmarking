#!/usr/bin/env python3
"""Group C stage 2: cache the training pool and the reward set R of one dataset at 64 px for the simulator.

Uses the same loaders and config as the real runs (a Group C stage 1 config), so pool and R are exactly theirs.
The test set is never loaded. Images: 256 px tensors from the loader, average-pooled 4x4 (kept as float16).
Masks: max-pooled 4x4 (a 64-px pixel is crack if any of its 16 source pixels is), as uint8.

  python scripts/revision/groupc_cache.py --config config/revision_C/S1/rvC_<ds>_even_s42.yaml --out <dir>
Writes <out>/<dataset>_64.npz (pool_x, pool_y, r_x, r_y, pool_names) and never overwrites.
"""
import argparse
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F
import yaml

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from src.data_modules.factory import load_dataset  # noqa: E402


def grab(ds, idx):
    xs, ys = [], []
    for k, i in enumerate(idx):
        x, y = ds[i]
        x = torch.as_tensor(x).float()
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        y = torch.as_tensor(y)
        y = (y.argmax(0) if y.dim() == 3 else y).float()
        xs.append(F.avg_pool2d(x[None], 4)[0].half().numpy())
        ys.append((F.max_pool2d(y[None, None], 4)[0, 0] > 0.5).numpy().astype(np.uint8))
        if k % 1000 == 0:
            print(f"  {k}/{len(idx)}", flush=True)
    return np.stack(xs), np.stack(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = types.SimpleNamespace(**yaml.safe_load(open(a.config)))
    path = os.path.join(a.out, f"{c.dataset}_64.npz")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    os.makedirs(a.out, exist_ok=True)
    tr = load_dataset(c, split="train")
    va = load_dataset(c, split="val")
    parts_x, parts_y, names = [], [], []
    x, y = grab(tr, range(len(tr))); parts_x.append(x); parts_y.append(y); names += [f"train:{i}" for i in range(len(tr))]
    if getattr(c, "pool", None):
        po = load_dataset(c, split="pool")
        x, y = grab(po, range(len(po))); parts_x.append(x); parts_y.append(y); names += [f"pool:{i}" for i in range(len(po))]
    rx, ry = grab(va, range(len(va)))
    px, py = np.concatenate(parts_x), np.concatenate(parts_y)
    np.savez(path + ".tmp.npz", pool_x=px, pool_y=py, r_x=rx, r_y=ry, pool_names=np.array(names))
    os.rename(path + ".tmp.npz", path)
    print(f"{path}: pool {px.shape} crack px {py.mean():.4f}; R {rx.shape} crack px {ry.mean():.4f}")


if __name__ == "__main__":
    main()
