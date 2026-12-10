#!/usr/bin/env python3
"""B5 controlled redundancy (revision/2026-12-10_addendum_C_B5_redundancy.md, section 3).

From the CrackSeg9k photo-split pool (addendum A) take one image per photo group (seed 20261210), drop one at
random so 1,288 remain, order them by a source-stratified seeded permutation (every prefix keeps the source mix).
Level m (1, 2, 4, 8): the first 1,288/m originals, each with copies 0..m-1 (copy 0 = the original).
Copy j >= 1 of original u: its own generator seeded (20261210, u, j): crop with side 80-95 % at a random position,
resized back (image bilinear, mask nearest), flip p = 0.5, brightness and contrast 0.9-1.1, JPEG q 85-95,
saved as PNG. Copies are nested across levels (level m uses copies 1..m-1 of the same sequence).

Output (never overwrites):
  <DATA>/crackseg9k_redund_20261210_files/{images,masks}/o<rank>_c<j>.png   real files (originals byte copies)
  <DATA>/crackseg9k_redund_20261210_m<m>/train/{images,masks}/...          relative symlinks into _files
  <DATA>/crackseg9k_redund_20261210_m<m>/{val,test}                        relative symlinks to the photo split
  <DATA>/crackseg9k_redund_20261210_m<m>/manifest.csv, split.json          (split.json: sizes.pool = 1288)
  <DATA>/crackseg9k_redund_20261210_build.json                             seeds, sizes, manifest md5s
Usage: python scripts/revision/make_cs_redundancy.py [--data DIR] [--limit-copies N]  (N: test builds only)
"""
import argparse, collections, csv, hashlib, io, json, os, random, shutil, sys

import numpy as np
from PIL import Image, ImageEnhance

SEED = 20261210
N_BASE = 1288
LEVELS = (1, 2, 4, 8)
TAG = "crackseg9k_redund_20261210"
SPLIT = "crackseg9k_photosplit_20261209"


def make_copy(img, mask, u, j):
    """Copy j (>= 1) of original rank u. img RGB PIL, mask L PIL. Deterministic."""
    rng = np.random.default_rng([SEED, int(u), int(j)])
    W, H = img.size
    s = rng.uniform(0.80, 0.95)
    cw, ch = max(1, round(s * W)), max(1, round(s * H))
    x0 = int(rng.integers(0, W - cw + 1)); y0 = int(rng.integers(0, H - ch + 1))
    flip = rng.random() < 0.5
    b = rng.uniform(0.9, 1.1); c = rng.uniform(0.9, 1.1)
    q = int(rng.integers(85, 96))
    box = (x0, y0, x0 + cw, y0 + ch)
    im = img.crop(box).resize((W, H), Image.BILINEAR)
    mk = mask.crop(box).resize((W, H), Image.NEAREST)
    if flip:
        im = im.transpose(Image.FLIP_LEFT_RIGHT); mk = mk.transpose(Image.FLIP_LEFT_RIGHT)
    im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(b)).enhance(c)
    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=q); buf.seek(0)
    im = Image.open(buf).convert("RGB")
    return im, mk, dict(scale=round(float(s), 4), box=box, flip=bool(flip), bright=round(float(b), 4),
                        contrast=round(float(c), 4), jpeg=q)


def base_set(split_csv):
    """One image per pool photo group, minus one, in source-stratified order. Returns list of csv rows."""
    rows = [r for r in csv.DictReader(open(split_csv)) if r["part"] == "train"]
    groups = collections.defaultdict(list)
    for r in rows:
        groups[int(r["group"])].append(r)
    rng = random.Random(SEED)
    pick = [rng.choice(sorted(groups[g], key=lambda r: r["file"])) for g in sorted(groups)]
    drop = rng.randrange(len(pick)); pick.pop(drop)
    assert len(pick) == N_BASE, len(pick)
    by_src = collections.defaultdict(list)
    for r in pick:
        by_src[r["source"]].append(r)
    keyed = []
    for src in sorted(by_src):
        items = sorted(by_src[src], key=lambda r: r["file"]); rng.shuffle(items)
        n = len(items)
        for i, r in enumerate(items):
            keyed.append(((i + rng.random()) / n, r))
    keyed.sort(key=lambda t: t[0])
    return [r for _, r in keyed]


def n_copies(rank):
    """How many copies (incl. copy 0) original `rank` needs across all levels."""
    return max(m for m in LEVELS if rank < N_BASE // m)


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("ALB_DATASETS", os.path.expanduser("~/Datasets")))
    ap.add_argument("--limit-copies", type=int, default=None, help="test builds: only originals with rank < N")
    a = ap.parse_args()
    src_root = f"{a.data}/{SPLIT}"
    files_dir = f"{a.data}/{TAG}_files"
    outs = {m: f"{a.data}/{TAG}_m{m}" for m in LEVELS}
    for p in [files_dir, *outs.values(), f"{a.data}/{TAG}_build.json"]:
        if os.path.exists(p):
            sys.exit(f"refusing to overwrite {p}")
    order = base_set(f"{src_root}/split.csv")
    limit = a.limit_copies or N_BASE
    os.makedirs(f"{files_dir}/images"); os.makedirs(f"{files_dir}/masks")
    params = []
    for u, r in enumerate(order[:limit]):
        img_p = os.path.realpath(f"{src_root}/train/images/{r['file']}")
        msk_p = os.path.realpath(f"{src_root}/train/masks/{r['file']}")
        shutil.copyfile(img_p, f"{files_dir}/images/o{u:04d}_c0.png")
        shutil.copyfile(msk_p, f"{files_dir}/masks/o{u:04d}_c0.png")
        img = Image.open(img_p).convert("RGB"); mask = Image.open(msk_p).convert("L")
        for j in range(1, n_copies(u)):
            im, mk, p = make_copy(img, mask, u, j)
            im.save(f"{files_dir}/images/o{u:04d}_c{j}.png"); mk.save(f"{files_dir}/masks/o{u:04d}_c{j}.png")
            params.append(dict(file=f"o{u:04d}_c{j}.png", **p))
    json.dump(params, open(f"{files_dir}/copy_params.json", "w"), indent=0)
    build = dict(rule="revision/2026-12-10_addendum_C_B5_redundancy.md section 3", seed=SEED, n_base=N_BASE,
                 limit=limit, levels={})
    for m in LEVELS:
        out = outs[m]
        n_orig = min(N_BASE // m, limit)
        man = []
        for sub in ("images", "masks"):
            os.makedirs(f"{out}/train/{sub}")
        for u in range(n_orig):
            r = order[u]
            for j in range(m):
                f = f"o{u:04d}_c{j}.png"
                for sub in ("images", "masks"):
                    os.symlink(f"../../../{TAG}_files/{sub}/{f}", f"{out}/train/{sub}/{f}")
                man.append(dict(file=f, original=f"o{u:04d}", rank=u, copy=j, source=r["source"],
                                group=r["group"], photo=r["photo"], base_file=r["file"]))
        for part in ("val", "test"):
            os.symlink(f"../{SPLIT}/{part}", f"{out}/{part}")
        with open(f"{out}/manifest.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(man[0])); w.writeheader(); w.writerows(man)
        sizes = dict(pool=len(man), originals=n_orig, copies_per_original=m,
                     val=len(os.listdir(f"{src_root}/val/images")), test=len(os.listdir(f"{src_root}/test/images")))
        json.dump(dict(rule=build["rule"], level=m, sizes=sizes), open(f"{out}/split.json", "w"), indent=1)
        build["levels"][m] = dict(folder=out, manifest_md5=md5(f"{out}/manifest.csv"), **sizes)
    json.dump(build, open(f"{a.data}/{TAG}_build.json", "w"), indent=1)
    print(json.dumps(build, indent=1))


if __name__ == "__main__":
    main()
