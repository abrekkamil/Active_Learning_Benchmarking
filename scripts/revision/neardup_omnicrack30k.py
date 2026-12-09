#!/usr/bin/env python3
"""OmniCrack30k (dedup manifest) near-duplicate check, same method and thresholds as the
CrackSeg9k audit (scripts/revision/neardup_crackseg9k.py): pHash 64 bit, near = pHash <= 6
and grey pixel difference <= 12 (64x64); exact = identical pixels. Read on the 256 px cache
(what the model sees). Roles = the Group A split: pool (manifest train minus R), R (100,
seed 12345), test (manifest test). Photo-level check where file names keep a photo id.
Audit only."""
import argparse, collections, csv, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neardup_crackseg9k import feats, mask_small
REPO = "/home3/vzcl68/Code/Active_Learning_Benchmarking"
MAN = "/home3/vzcl68/Code/Federated_Learning/manifests/omnicrack30k_9kformat.csv"
CACHE = "/home3/vzcl68/Datasets/OmniCrack30k_cache256"

def photo(src, stem):
    if src == "TopoDS":
        m = re.match(r"OC_TopoDS_(.+?)_\d+_\d+_\d+(_mask)?$", stem); return m.group(1) if m else None
    if src == "DIC":
        m = re.match(r"(OC_DIC_SVS_\d+_.+?_RSC?\d+)", stem); return m.group(1) if m else None
    if src in ("CrackLS315", "Stone331"):
        return stem.rsplit("-", 1)[0]
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, REPO)
    from src.data_modules.omnicrack30k import OmniCrack30kDataset
    role, src = {}, {}
    for sp, name in (("train", "pool"), ("val", "R"), ("test", "test")):
        for r in OmniCrack30kDataset(MAN, sp, 256, val_count=100, val_seed=12345, cache_dir=CACHE).rows:
            role[r["stem"]] = name; src[r["stem"]] = r["source"]
    stems = sorted(role); n = len(stems)
    print("split", collections.Counter(role.values()))
    with Pool(16) as p:
        df = p.map(feats, [f"{CACHE}/images/{s}.png" for s in stems], chunksize=64)
    H = np.stack([np.unpackbits(f[1])[:63] for f in df]).astype(np.float32) * 2 - 1
    S = np.stack([f[2] for f in df]).astype(np.float32)
    rows = []
    for i0 in range(0, n, 1024):
        d = (63 - H[i0:i0 + 1024] @ H.T) / 2
        for i, j in zip(*np.nonzero(d <= 10)):
            i += i0
            if j <= i: continue
            h = int(round(d[i - i0, j])); pix = float(np.abs(S[i] - S[j]).mean())
            mi, mj = mask_small(f"{CACHE}/masks/{stems[i]}.png"), mask_small(f"{CACHE}/masks/{stems[j]}.png")
            den = mi.sum() + mj.sum(); dice = float(2 * (mi & mj).sum() / den) if den else 1.0
            rows.append(dict(a=stems[i], b=stems[j], role_a=role[stems[i]], role_b=role[stems[j]],
                             src_a=src[stems[i]], src_b=src[stems[j]], phash=h, pixdiff=round(pix, 2),
                             mask_dice=round(dice, 3), exact=df[i][0] == df[j][0], near=(h <= 6 and pix <= 12)))
    rows.sort(key=lambda r: (r["phash"], r["pixdiff"]))
    with open(f"{a.out}/neardup_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    key = lambda r: "-".join(sorted([r["role_a"], r["role_b"]]))
    near = [r for r in rows if r["near"]]
    cross_test = {(r["a"] if r["role_a"] == "test" else r["b"]) for r in near if r["role_a"] != r["role_b"] and "test" in (r["role_a"], r["role_b"])}
    # photo-level
    ph = {}
    for s in sorted(set(src.values())):
        ss = [t for t in stems if src[t] == s]; ids = {t: photo(s, t) for t in ss}
        if any(v is None for v in ids.values()):
            ph[s] = dict(images=len(ss), parsed=False); continue
        sp = collections.defaultdict(set)
        for t in ss: sp[ids[t]].add("test" if role[t] == "test" else "train")
        both = {k for k, v in sp.items() if len(v) == 2}
        tt = [t for t in ss if role[t] == "test"]
        ph[s] = dict(images=len(ss), parsed=True, photos=len(sp), photos_in_both=len(both),
                     test_images=len(tt), test_from_a_train_photo=sum(ids[t] in both for t in tt))
    summ = dict(n_images=n, split=dict(collections.Counter(role.values())),
                pairs_phash_le10=len(rows), near_pairs=len(near), exact_pairs=sum(r["exact"] for r in rows),
                near_by_split_pair=dict(collections.Counter(key(r) for r in near)),
                exact_by_split_pair=dict(collections.Counter(key(r) for r in rows if r["exact"])),
                near_by_source_pair=dict(collections.Counter("-".join(sorted([r["src_a"], r["src_b"]])) for r in near)),
                cross_split_near_by_source_pair=dict(collections.Counter("-".join(sorted([r["src_a"], r["src_b"]])) for r in near if r["role_a"] != r["role_b"])),
                test_images_with_a_near_dup_in_pool_or_R=len(cross_test),
                by_band={f"phash<={t}": sum(1 for r in rows if r["phash"] <= t) for t in (0, 2, 4, 6, 8, 10)},
                photo_level=ph,
                test_per_source=dict(collections.Counter(src[t] for t in stems if role[t] == "test")))
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))
    from PIL import ImageDraw
    def sheet(sel, name, title):
        sel = sel[:24]
        if not sel: return
        T = 160; W = Image.new("RGB", (4 * T * 2 + 30, 20 + ((len(sel) + 3) // 4) * (T + 28)), "white")
        dr = ImageDraw.Draw(W); dr.text((4, 4), title, fill="black")
        for k, r in enumerate(sel):
            x = (k % 4) * (2 * T + 10); y = 20 + (k // 4) * (T + 28)
            for m, s in enumerate((r["a"], r["b"])):
                W.paste(Image.open(f"{CACHE}/images/{s}.png").convert("RGB").resize((T, T)), (x + m * T, y))
            dr.text((x + 2, y + T + 2), f"{r['role_a']}/{r['role_b']} {r['src_a']}/{r['src_b']} h{r['phash']} px{r['pixdiff']} md{r['mask_dice']}", fill="black")
        W.save(f"{a.out}/{name}")
    sheet([r for r in near if r["role_a"] != r["role_b"]], "sheet_near_cross_split.png", "OmniCrack30k: near duplicates across pool / R / test")
    sheet([r for r in rows if not r["near"] and r["phash"] <= 8 and r["role_a"] != r["role_b"]], "sheet_just_outside_cross.png", "Across parts, close but NOT counted")

if __name__ == "__main__":
    main()
