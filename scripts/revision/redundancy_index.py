#!/usr/bin/env python3
"""B5 pre-labelling redundancy index (revision/2026-12-10_addendum_C_B5_redundancy.md, section 4).

Label-free; reads images only (never masks, never a trained crack model).
  I_nn (primary):  mean over pool images of the cosine similarity to the most similar OTHER pool image;
                   features = ImageNet ResNet-18 global-average-pooled (torchvision weights from the local
                   torch cache, no download), image resized to 224 x 224, ImageNet normalisation.
  I_ph (secondary): share of pool images with another pool image within pHash Hamming distance 8
                   (pHash as in neardup_crackseg9k.py, addendum A's threshold).
Pools (the exact training pools the runs use, listed by the repo's own loaders):
  B5 levels m1/m2/m4/m8; DeepCrack B1 pool (250); CrackSeg9k photo-split pool (7,224);
  OmniCrack30k dedup B1 pool (13,963, 256 px cache).
Index check (pre-registered): I_nn must rise strictly m1 < m2 < m4 < m8.
Output: <out>/redundancy_index.json, <out>/nn_<pool>.npy (per-image nearest-neighbour similarity). Never overwrites.
Usage: python scripts/revision/redundancy_index.py --out results/revision_B5/index [--pools ...] [--workers 16]
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch
import torchvision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from neardup_crackseg9k import feats  # noqa: E402

DATA = os.environ.get("ALB_DATASETS", os.path.expanduser("~/Datasets"))
MAN = os.environ.get("ALB_MANIFESTS", os.path.expanduser("~/Code/Federated_Learning/manifests"))
WEIGHTS = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def pool_paths(name):
    if name.startswith("b5_m"):
        from src.data_modules.CrackSeg9K import CrackSeg9KDataset
        d = CrackSeg9KDataset(f"{DATA}/crackseg9k_redund_20261210_{name[3:]}", "train", 256,
                              val_source="dir", val_fraction=0.0)
        return [os.path.join(d.image_dir, s[0]) for s in d.samples]
    if name == "crackseg9k_pg":
        from src.data_modules.CrackSeg9K import CrackSeg9KDataset
        d = CrackSeg9KDataset(f"{DATA}/crackseg9k_photosplit_20261209", "train", 256,
                              val_source="dir", val_fraction=0.0)
        return [os.path.join(d.image_dir, s[0]) for s in d.samples]
    if name == "deepcrack":
        from src.data_modules.deepcrack import DeepCrackSegmentationDataset
        d = DeepCrackSegmentationDataset(f"{DATA}/DeepCrack", "train", 256, val_source="train",
                                         val_fraction=0.0, val_seed=12345, val_count=50)
        return [os.path.join(d.image_dir, s[0]) for s in d.samples]
    if name == "omnicrack30k":
        from src.data_modules.omnicrack30k import OmniCrack30kDataset
        cache = f"{DATA}/OmniCrack30k_cache256"
        d = OmniCrack30kDataset(f"{MAN}/omnicrack30k_9kformat.csv", "train", 256, val_count=100,
                                val_seed=12345, cache_dir=cache)
        return [f"{cache}/images/{r['stem']}.png" for r in d.rows]
    raise ValueError(name)


def load224(path):
    a = np.asarray(Image.open(path).convert("RGB").resize((224, 224), Image.BILINEAR), np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)


def cnn_feats(paths, workers, batch=128):
    net = torchvision.models.resnet18(weights=None)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    net.fc = torch.nn.Identity(); net.eval()
    out = []
    with Pool(workers) as p, torch.no_grad():
        for i in range(0, len(paths), batch):
            x = torch.from_numpy(np.stack(p.map(load224, paths[i:i + batch])))
            f = net(x)
            out.append(torch.nn.functional.normalize(f, dim=1).numpy())
    return np.concatenate(out).astype(np.float32)


def nn_sim(F, chunk=2048):
    n = len(F); best = np.empty(n, np.float32)
    for i in range(0, n, chunk):
        s = F[i:i + chunk] @ F.T
        s[np.arange(len(s)), np.arange(i, i + len(s))] = -np.inf
        best[i:i + chunk] = s.max(1)
    return best


def ph_share(paths, workers, thr=8, chunk=2048):
    with Pool(workers) as p:
        df = p.map(feats, paths, chunksize=64)
    H = np.stack([np.unpackbits(f[1])[:63] for f in df]).astype(np.float32) * 2 - 1
    n = len(H); has = np.zeros(n, bool)
    for i in range(0, n, chunk):
        d = (63 - H[i:i + chunk] @ H.T) / 2
        d[np.arange(len(d)), np.arange(i, i + len(d))] = 99
        has[i:i + chunk] = (d <= thr).any(1)
    return float(has.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--pools", nargs="+",
                    default=["b5_m1", "b5_m2", "b5_m4", "b5_m8", "deepcrack", "crackseg9k_pg", "omnicrack30k"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/redundancy_index.json"):
        sys.exit(f"refusing to overwrite {a.out}/redundancy_index.json")
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(a.workers)
    res = dict(rule="revision/2026-12-10_addendum_C_B5_redundancy.md section 4",
               encoder="torchvision resnet18 ImageNet (resnet18-f37072fd.pth), GAP, 224 px", pools={})
    for name in a.pools:
        t = time.time()
        paths = pool_paths(name)
        F = cnn_feats(paths, a.workers)
        nn = nn_sim(F)
        np.save(f"{a.out}/nn_{name}.npy", nn)
        res["pools"][name] = dict(n=len(paths), I_nn=round(float(nn.mean()), 4),
                                  I_nn_median=round(float(np.median(nn)), 4),
                                  share_nn_ge_0_95=round(float((nn >= 0.95).mean()), 4),
                                  I_ph=round(ph_share(paths, a.workers), 4), seconds=round(time.time() - t, 1))
        print(name, res["pools"][name], flush=True)
    lv = [res["pools"].get(f"b5_m{m}", {}).get("I_nn") for m in (1, 2, 4, 8)]
    if None not in lv:
        res["index_check"] = dict(I_nn_by_level=lv, passes=bool(all(x < y for x, y in zip(lv, lv[1:]))))
        print("index check:", res["index_check"])
    json.dump(res, open(f"{a.out}/redundancy_index.json", "w"), indent=1)


if __name__ == "__main__":
    main()
