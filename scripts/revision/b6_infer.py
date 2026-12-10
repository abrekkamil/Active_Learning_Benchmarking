#!/usr/bin/env python3
"""B6 part 4: inference of each run's final checkpoint on its test set
(revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md, sections 4 and 6).

Per run (a result JSON): load last.pth from the run's own checkpoint folder
(<checkpoint_dir>/<date folder of the JSON>/<experiment>_<cold start>_<query>_<stamp of the JSON>/last.pth),
build its test set exactly as the run did (load_dataset on its own config), predict (argmax at 256 px, batch 1, as
evaluate()), and store per test image: [tp, fp, fn], thin/medium/wide [skeleton pixels, hits within 2 px],
clDice counts, predicted and ground-truth components.
  W1  re-inference = the logged final per-image counts: pooled F1 within 1e-3 and, on >= 99 % of images, every
      count within 2 px of the log (dated change in addendum D, 10 Dec: CPU/GPU argmax rounding)
  W2  checkpoint config = run config (name, seed, data), checkpoint labelled count = the run's last
Width-bin edges come from b6_masks.py (<masks>/<dataset>.json), computed from test masks only.
Output <out>/<experiment>.json (never overwrites). --map OLD=NEW rewrites path prefixes in the run config (tests).
Usage: python scripts/revision/b6_infer.py --masks DIR --out DIR RUN.json [...] [--map OLD=NEW ...]
"""
import argparse, glob, json, os, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
import b6_lib as L  # noqa: E402
from b6_masks import load_cfg  # noqa: E402


def remap(c, maps):
    out = {}
    for k, v in c.items():
        if isinstance(v, str):
            for old, new in maps:
                if v.startswith(old):
                    v = new + v[len(old):]
        out[k] = v
    return out


def ckpt_path(run_json, c):
    date = os.path.basename(os.path.dirname(run_json))
    stamp = os.path.splitext(os.path.basename(run_json))[0].rsplit("_", 1)[1]
    return os.path.join(c["checkpoint_dir"], date,
                        f"{c['experiment_name']}_{c['cold_start_strategy']}_{c['query_strategy']}_{stamp}", "last.pth")


def infer_run(run_json, masks_dir, maps, device, gt_cache):
    from src.data_modules.factory import load_dataset
    from src.networks.unet import UNetExact
    d = json.load(open(run_json)); c = remap(d["config"], maps); h = d["history"]
    res = dict(run=run_json, experiment=c["experiment_name"], dataset=c["dataset"], seed=c["seed"])
    cp = ckpt_path(run_json, c); res["checkpoint"] = cp
    payload = torch.load(cp, map_location="cpu", weights_only=False)
    pc = remap(payload.get("config", {}), maps)
    w2 = [k for k in ("experiment_name", "seed", "data_dir", "dataset") if pc.get(k) != c.get(k)]
    if payload.get("labeled_count") != (h.get("labeled_count") or [None])[-1]:
        w2.append(f"labeled_count {payload.get('labeled_count')} vs {(h.get('labeled_count') or [None])[-1]}")
    res["W2"] = "ok" if not w2 else f"FAIL {w2}"
    net = UNetExact(in_channels=3, out_channels=2, norm=c.get("unet_norm", "bn"))
    net.load_state_dict(payload["state_dict"]); net.to(device).eval()
    edges = json.load(open(f"{masks_dir}/{c['dataset']}.json"))["test"]["width_edges"]
    res["width_edges"] = edges
    test = load_dataset(load_cfg(c), "test")
    dl = torch.utils.data.DataLoader(test, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    key = (c["dataset"], c["data_dir"], len(test))
    cache = gt_cache.setdefault(key, {})
    pi, thin, cl, comp = [], [], [], []
    with torch.no_grad():
        for i, (img, m) in enumerate(dl):
            pred = net(img.to(device)).argmax(1)[0].cpu().numpy() == 1
            m = m[0]; gt = (m.argmax(0) if m.dim() == 3 else m).numpy() == 1
            tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
            pi.append([tp, fp, fn])
            thin.append(L.thin_counts(gt, pred, edges).tolist())
            cl.append(L.cldice_counts(pred, gt))
            if i not in cache:
                cache[i] = L.components(gt)
            comp.append([L.components(pred), cache[i]])
    res.update(per_image_counts=pi, thin=thin, cldice=cl, components=comp)
    logged = (h.get("test_curve_per_image") or [None])[-1]
    if logged is None or len(logged) != len(pi):
        res["W1"] = f"FAIL no or wrong-length logged counts ({None if logged is None else len(logged)} vs {len(pi)})"
    else:
        same = sum(1 for a, b in zip(pi, logged) if list(a) == list(b)) / len(pi)
        close = sum(1 for a, b in zip(pi, logged) if max(abs(x - y) for x, y in zip(a, b)) <= 2) / len(pi)
        f = lambda cs: 2 * sum(x[0] for x in cs) / max(1, sum(2 * x[0] + x[1] + x[2] for x in cs))
        df1 = abs(f(pi) - f(logged))
        res["W1"] = ("ok" if (df1 <= 1e-3 and close >= 0.99) else "FAIL") + \
            f" (pooled F1 diff {df1:.2e}, within 2 px {close:.4f}, identical {same:.4f})"
        res["f1_reinfer"], res["f1_logged"] = f(pi), f(logged)
    t = np.array(thin).sum(0)
    res["thin_recall"] = {b: (float(t[k, 1] / t[k, 0]) if t[k, 0] else None) for k, b in enumerate(L.BINS)}
    res["cldice_pooled"] = L.cldice(np.array(cl).sum(0).tolist())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--map", nargs="*", default=[], help="OLD=NEW path prefix rewrites (tests)")
    a = ap.parse_args()
    maps = [tuple(m.split("=", 1)) for m in a.map]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    gt_cache, n_bad = {}, 0
    for r in a.runs:
        exp = json.load(open(r))["config"]["experiment_name"]
        p = f"{a.out}/{exp}.json"
        if os.path.exists(p):
            print(f"=== {exp}: exists, skipped"); continue
        t = time.time()
        try:
            res = infer_run(r, a.masks, maps, device, gt_cache)
        except Exception as e:   # e.g. a run killed before its last.pth: report, write nothing, go on
            print(f"=== {exp}: FAILED {type(e).__name__}: {e}", flush=True); n_bad += 1; continue
        json.dump(res, open(p, "w"))
        n_bad += not (res["W1"].startswith("ok") and res["W2"] == "ok")
        print(f"=== {exp}: W1 {res['W1']} | W2 {res['W2']} | thin recall {res['thin_recall']} | "
              f"clDice {res['cldice_pooled']:.4f} | {time.time() - t:.0f}s", flush=True)
    print("ALL W1/W2 PASS" if n_bad == 0 else f"{n_bad} RUNS FAILED W1/W2")


if __name__ == "__main__":
    main()
