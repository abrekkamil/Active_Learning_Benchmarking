#!/usr/bin/env python3
"""256 px copies of the OmniCrack30k train + test rows (dedup manifest), so the loader
reads small files. Same resampling as the loader (image bilinear, mask nearest), so a
cached copy gives the identical tensor; checked on a sample at the end. Resumable.
Usage: python make_oc_cache.py <manifest.csv> <cache_dir> [workers]
"""
import csv, os, sys, random
from multiprocessing import Pool
from PIL import Image

MAN, OUT = sys.argv[1], sys.argv[2]
W = int(sys.argv[3]) if len(sys.argv) > 3 else 8
S = 256

def one(r):
    oi = os.path.join(OUT, "images", r["stem"] + ".png")
    om = os.path.join(OUT, "masks", r["stem"] + ".png")
    if os.path.exists(oi) and os.path.exists(om):
        return 0
    im = Image.open(r["image_path"]).convert("RGB").resize((S, S), Image.BILINEAR)
    m = Image.open(r["mask_path"]).convert("L").resize((S, S), Image.NEAREST)
    im.save(oi + ".tmp.png"); m.save(om + ".tmp.png")
    os.replace(oi + ".tmp.png", oi); os.replace(om + ".tmp.png", om)
    return 1

if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(MAN)) if r["split"] in ("train", "test")]
    os.makedirs(os.path.join(OUT, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "masks"), exist_ok=True)
    with Pool(W) as p:
        n = sum(p.imap_unordered(one, rows, chunksize=32))
    print(f"wrote {n}, total rows {len(rows)}")
    # equality check against the loader's own transform
    import torch
    from torchvision import transforms
    ti = transforms.Compose([transforms.Resize((S, S)), transforms.ToTensor()])
    tm = transforms.Compose([transforms.Resize((S, S), interpolation=Image.NEAREST), transforms.ToTensor()])
    big = [r for r in rows if (r["width"], r["height"]) != ("256", "256")]
    sample = random.Random(0).sample(big, 40) + random.Random(1).sample(rows, 20)
    worst_i = worst_m = 0.0
    for r in sample:
        a = ti(Image.open(r["image_path"]).convert("RGB"))
        b = ti(Image.open(os.path.join(OUT, "images", r["stem"] + ".png")).convert("RGB"))
        worst_i = max(worst_i, (a - b).abs().max().item())
        a = (tm(Image.open(r["mask_path"]).convert("L")) > 0.5)
        b = (tm(Image.open(os.path.join(OUT, "masks", r["stem"] + ".png")).convert("L")) > 0.5)
        worst_m = max(worst_m, (a != b).float().mean().item())
    print(f"check on {len(sample)} rows: max image diff {worst_i:.6f}, max mask pixel mismatch {worst_m:.6f}")
    missing = [r["stem"] for r in rows if not os.path.exists(os.path.join(OUT, "images", r["stem"] + ".png"))]
    print("missing", len(missing))
