#!/usr/bin/env python3
"""CrackSeg9k near-duplicate check and source allocation (CACAIE revision, R1.1 / R1.2).

Audit only: reads images, trains nothing, changes no split.

1. Map every file of ~/Datasets/crackseg9k_disk (renumbered) to its original name and
   source via an exact pixel hash against the manifest's original images.
2. Perceptual hash (pHash, 64 bit: 32x32 grey, 2-D DCT, top-left 8x8 without DC, median)
   of every image; Hamming distance for all pairs.
3. Each pair within distance 10 is checked on pixels: mean absolute difference of
   64x64 grey copies (0-255), and the Dice of the two masks.
4. Pairs are counted by where the two images sit in the revision split:
   pool (train minus R), R (100 train images, seed 12345, as in the Group A runs), test.
   A pair counts as a NEAR DUPLICATE if pHash distance <= 6 AND pixel difference <= 12
   (fixed before running; the contact sheets show pairs on both sides of the line).
5. Source allocation: images per source in pool / R / test.

Output: <out>/neardup_pairs.csv, summary.json, summary.md, sheet_*.png
Limit: crops from one larger photo (Crack500, Rissbilder) that only overlap are not found.
"""
import argparse, csv, hashlib, json, os, sys, collections
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw

REPO = "/home3/vzcl68/Code/Active_Learning_Benchmarking"
DISK = "/home3/vzcl68/Datasets/crackseg9k_disk"
MAN = "/home3/vzcl68/Code/Federated_Learning/manifests/crackseg9k_manifest.csv"
N = 32
_D = np.array([[np.cos(np.pi * (2 * x + 1) * u / (2 * N)) for x in range(N)] for u in range(N)], np.float64)


def feats(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    exact = hashlib.md5(a.tobytes()).hexdigest()
    g = np.asarray(im.convert("L").resize((N, N), Image.BILINEAR), np.float64)
    c = (_D @ g @ _D.T)[:8, :8].flatten()[1:]
    bits = c > np.median(c)
    small = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.uint8)
    return exact, np.packbits(np.concatenate([bits, [False]])), small


def mask_small(path):
    return np.asarray(Image.open(path).convert("L").resize((64, 64), Image.NEAREST)) > 127


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # revision split, exactly as the runs build it
    sys.path.insert(0, REPO)
    from src.data_modules.CrackSeg9K import CrackSeg9KDataset
    kw = dict(root_dir=DISK, img_size=256, val_source="train", val_fraction=0.0, val_seed=12345, val_count=100)
    role = {}
    for split, name in (("train", "pool"), ("val", "R"), ("test", "test")):
        ds = CrackSeg9KDataset(split=split, **kw)
        for s in ds.samples:
            p = s[0] if isinstance(s, (tuple, list)) else s
            role[os.path.join(ds.image_dir, p)] = name
    disk = sorted(role)
    print("split sizes", collections.Counter(role.values()))

    man = list(csv.DictReader(open(MAN)))
    with Pool(a.workers) as pool:
        df = pool.map(feats, disk, chunksize=64)
        mf = pool.map(feats, [r["image_path"] for r in man], chunksize=64)
    by_exact = collections.defaultdict(list)
    for r, f in zip(man, mf):
        by_exact[f[0]].append(r)
    src, stem, unmapped = [], [], 0
    for p, f in zip(disk, df):
        hit = by_exact.get(f[0], [])
        if len(hit) >= 1:
            src.append(hit[0]["source"]); stem.append(hit[0]["stem"] + ("" if len(hit) == 1 else f" (+{len(hit)-1} exact)"))
        else:
            src.append("?"); stem.append("?"); unmapped += 1
    print("unmapped to a source:", unmapped)

    H = np.stack([np.unpackbits(f[1])[:63] for f in df]).astype(np.float32) * 2 - 1
    S = np.stack([f[2] for f in df]).astype(np.float32)
    n = len(disk); pairs = []
    for i0 in range(0, n, 1024):
        d = (63 - H[i0:i0 + 1024] @ H.T) / 2
        ii, jj = np.nonzero(d <= 10)
        for i, j in zip(ii + i0, jj):
            if j > i:
                pairs.append((i, j, int(round(d[i - i0, j]))))
    print("pairs within pHash 10:", len(pairs))
    mdir = {p: p.replace("/images/", "/masks/") for p in disk}
    rows = []
    for i, j, h in pairs:
        pix = float(np.abs(S[i] - S[j]).mean())
        try:
            mi, mj = mask_small(mdir[disk[i]]), mask_small(mdir[disk[j]])
            den = mi.sum() + mj.sum(); dice = float(2 * (mi & mj).sum() / den) if den else 1.0
        except Exception:
            dice = float("nan")
        rows.append(dict(a=os.path.relpath(disk[i], DISK), b=os.path.relpath(disk[j], DISK),
                         role_a=role[disk[i]], role_b=role[disk[j]], src_a=src[i], src_b=src[j],
                         stem_a=stem[i], stem_b=stem[j], phash=h, pixdiff=round(pix, 2), mask_dice=round(dice, 3),
                         exact=df[i][0] == df[j][0], near=(h <= 6 and pix <= 12)))
    rows.sort(key=lambda r: (r["phash"], r["pixdiff"]))
    with open(os.path.join(a.out, "neardup_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["a"]); w.writeheader(); w.writerows(rows)

    def key(r): return "–".join(sorted([r["role_a"], r["role_b"]]))
    near = [r for r in rows if r["near"]]
    summ = dict(
        n_images=n, split=dict(collections.Counter(role.values())), unmapped=unmapped,
        pairs_phash_le10=len(rows), near_pairs=len(near), exact_pairs=sum(r["exact"] for r in rows),
        near_by_split_pair=dict(collections.Counter(key(r) for r in near)),
        exact_by_split_pair=dict(collections.Counter(key(r) for r in rows if r["exact"])),
        near_by_source_pair=dict(collections.Counter("–".join(sorted([r["src_a"], r["src_b"]])) for r in near)),
        near_mask_dice_lt_0_5=sum(1 for r in near if r["mask_dice"] == r["mask_dice"] and r["mask_dice"] < 0.5),
        test_images_with_a_near_dup_in_pool_or_R=len({(r["a"] if r["role_a"] == "test" else r["b"]) for r in near
                                                        if r["role_a"] != r["role_b"] and "test" in (r["role_a"], r["role_b"])}),
        R_images_with_a_near_dup_in_pool=len({(r["a"] if r["role_a"] == "R" else r["b"]) for r in near if {r["role_a"], r["role_b"]} == {"R", "pool"}}),
        by_band={f"phash<={t}": sum(1 for r in rows if r["phash"] <= t) for t in (0, 2, 4, 6, 8, 10)},
    )
    alloc = collections.defaultdict(collections.Counter)
    for p, s in zip(disk, src):
        alloc[s][role[p]] += 1
    summ["source_allocation"] = {s: dict(c) for s, c in sorted(alloc.items())}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))

    # contact sheets: cross-split near duplicates, and pairs just outside the line
    def sheet(sel, name, title):
        sel = sel[:24]
        if not sel: return
        T = 160; W = Image.new("RGB", (4 * T * 2 + 3 * 10, 20 + ((len(sel) + 3) // 4) * (T + 28)), "white")
        dr = ImageDraw.Draw(W); dr.text((4, 4), title, fill="black")
        for k, r in enumerate(sel):
            x = (k % 4) * (2 * T + 10); y = 20 + (k // 4) * (T + 28)
            for m, rel in enumerate((r["a"], r["b"])):
                W.paste(Image.open(os.path.join(DISK, rel)).convert("RGB").resize((T, T)), (x + m * T, y))
            dr.text((x + 2, y + T + 2), f"{r['role_a']}/{r['role_b']} {r['src_a']}/{r['src_b']} h{r['phash']} px{r['pixdiff']} md{r['mask_dice']}", fill="black")
        W.save(os.path.join(a.out, name))
    cross = [r for r in near if r["role_a"] != r["role_b"]]
    sheet(cross, "sheet_near_cross_split.png", "Near duplicates across pool / R / test")
    sheet([r for r in rows if not r["near"] and r["phash"] <= 8], "sheet_just_outside.png", "Close but NOT counted (pHash 7-8 or pixel diff > 12)")
    sheet(near, "sheet_near_all.png", "Near duplicates, all")


if __name__ == "__main__":
    main()
