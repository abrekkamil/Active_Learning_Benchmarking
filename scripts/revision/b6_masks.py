#!/usr/bin/env python3
"""B6 model-free mask statistics (revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md, sections 4-6).

Per dataset (deepcrack, crackseg9k_pg, omnicrack30k), with the datasets built exactly as the B1 runs build them
(load_dataset on the B1 config; masks = the loader's own 256 px resize and threshold):
  test: ground-truth crack pixels per image (for W3), width-bin edges = tertiles of all test skeleton-pixel widths,
        skeleton pixels per bin per image;
  pool: per pool image (loader index order): crack pixels, traced length, components, empty (cost proxy).
No prediction or model is read. Output <out>/<dataset>.json (never overwrites).
W3: --w3 RUN.json ...  checks ground-truth pixels = tp + fn of every logged per-image entry of those runs.
Usage: python scripts/revision/b6_masks.py --out results/revision_B6/masks [--datasets ...] [--w3 runs...]
"""
import argparse, json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import b6_lib as L  # noqa: E402

CFG = os.path.join(REPO, "config/revision_B/B1/rvB_{ds}_random_s42.yaml")


def load_cfg(path_or_dict):
    from config.config import ActiveLearningConfig
    if isinstance(path_or_dict, dict):
        import tempfile, yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(path_or_dict, f); p = f.name
        c = ActiveLearningConfig.from_yaml(p); os.unlink(p); return c
    return ActiveLearningConfig.from_yaml(path_or_dict)


def masks(dataset, workers):
    dl = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers)
    for _, m in dl:
        m = m[0]
        yield (m.argmax(0) if m.dim() == 3 else m).numpy() == 1


def names(dataset):
    if hasattr(dataset, "samples"):
        return [s[0] for s in dataset.samples]
    if hasattr(dataset, "rows"):
        return [r["stem"] for r in dataset.rows]
    return None


def cluster_cfg(path):
    """The B1 config with NCC paths mapped to this cluster (ALB_DATASETS / ALB_MANIFESTS, as the job scripts set)."""
    import yaml
    c = yaml.safe_load(open(path))
    maps = [("/home3/vzcl68/Datasets", os.environ.get("ALB_DATASETS")),
            ("/home3/vzcl68/Code/Federated_Learning/manifests", os.environ.get("ALB_MANIFESTS"))]
    for k, v in c.items():
        for old, new in maps:
            if new and isinstance(v, str) and v.startswith(old):
                c[k] = new + v[len(old):]
    return c


def stats(ds, workers):
    """NB: DeepCrack's test set and CrackSeg9k's pre-split folders are listed in directory order (os.listdir),
    which differs between clusters; run this on the cluster where the runs ran, so indices match the logs."""
    import socket
    from src.data_modules.factory import load_dataset
    cfg = load_cfg(cluster_cfg(CFG.format(ds=ds)))
    test = load_dataset(cfg, "test"); pool = load_dataset(cfg, "train")
    gt_px, widths, per_img_w = [], [], []
    for g in masks(test, workers):
        gt_px.append(int(g.sum()))
        _, w = L.gt_widths(g); widths.append(w); per_img_w.append(w)
    allw = np.concatenate(widths)
    edges = [float(np.quantile(allw, 1 / 3)), float(np.quantile(allw, 2 / 3))]
    per_bin = [np.bincount(L.bin_of(w, edges), minlength=3).tolist() if len(w) else [0, 0, 0] for w in per_img_w]
    tot = np.array(per_bin).sum(0)
    cost = [L.cost_stats(g) for g in masks(pool, workers)]
    return dict(rule="revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md", dataset=ds,
                config=CFG.format(ds=ds), data_dir=cfg.data_dir, host=socket.gethostname(),
                test=dict(n=len(gt_px), n_empty=sum(1 for x in gt_px if x == 0), gt_pixels=gt_px,
                          width_edges=edges, bin_totals=tot.tolist(), bin_share=(tot / tot.sum()).round(4).tolist(),
                          width_quantiles={str(q): float(np.quantile(allw, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
                          skeleton_per_bin=per_bin, names=names(test)),
                pool=dict(n=len(cost), names=names(pool), cost=cost,
                          totals={k: int(sum(c[k] for c in cost)) for k in ("pixels", "length", "components", "empty")}))


def w3(mask_json, runs):
    gt = json.load(open(mask_json))["test"]["gt_pixels"]
    ok = True
    for r in runs:
        h = json.load(open(r))["history"]
        for ci, pi in enumerate(h.get("test_curve_per_image", [])):
            if [t + fn for t, _, fn in pi] != gt:
                bad = sum(1 for (t, _, fn), g in zip(pi, gt) if t + fn != g)
                print(f"W3 FAIL {os.path.basename(r)} cycle {ci}: {bad} of {len(gt)} images differ"); ok = False
                break
    print("W3", "ok" if ok else "FAILED", f"({len(runs)} runs, {len(gt)} test images)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["deepcrack", "crackseg9k_pg", "omnicrack30k"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--w3", nargs="*", default=None, help="run JSONs to check against <out>/<dataset>.json")
    a = ap.parse_args()
    if a.w3 is not None:
        ok = w3(f"{a.out}/{a.datasets[0]}.json", a.w3); sys.exit(0 if ok else 1)
    os.makedirs(a.out, exist_ok=True)
    for ds in a.datasets:
        p = f"{a.out}/{ds}.json"
        if os.path.exists(p):
            sys.exit(f"refusing to overwrite {p}")
        s = stats(ds, a.workers)
        json.dump(s, open(p, "w"))
        print(ds, "test", s["test"]["n"], "empty", s["test"]["n_empty"], "edges", s["test"]["width_edges"],
              "bin share", s["test"]["bin_share"], "| pool", s["pool"]["n"], s["pool"]["totals"], flush=True)


if __name__ == "__main__":
    main()
