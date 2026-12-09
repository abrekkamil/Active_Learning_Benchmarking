#!/usr/bin/env python3
"""Draw the photo-grouped CrackSeg9k split (addendum A, 9 Dec 2026) and build the
pre-split folder of symlinks. Rule fixed in revision/2026-12-09_addendum_A_crackseg9k_photo_split.md.
Refuses to overwrite an existing output folder."""
import collections, csv, json, os, random, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neardup_crackseg9k import feats, DISK, MAN          # same hashes as the audit
from photo_groups_crackseg9k import photo                 # same photo-id parser

OUT = os.path.expanduser("~/Datasets/crackseg9k_photosplit_20261209")

def main():
    if os.path.exists(OUT):
        raise SystemExit(f"refusing to overwrite {OUT}")
    disk = [(sp, f) for sp in ("train", "test") for f in sorted(os.listdir(f"{DISK}/{sp}/images"))]
    paths = [f"{DISK}/{sp}/images/{f}" for sp, f in disk]
    man = list(csv.DictReader(open(MAN)))
    with Pool(16) as p:
        df = p.map(feats, paths, chunksize=64)
        mf = p.map(feats, [r["image_path"] for r in man], chunksize=64)
    by_exact = collections.defaultdict(list)
    for r, f in zip(man, mf): by_exact[f[0]].append(r)
    n = len(disk)
    src, pid = [], []
    for (sp, _), f in zip(disk, df):
        hits = by_exact[f[0]]
        # an exact copy may have several original names: prefer the one whose official split matches
        h = [r for r in hits if r["split"] == sp] or hits
        src.append(h[0]["source"]); pid.append(h[0]["source"] + "|" + photo(h[0]["source"], h[0]["stem"]))
    par = list(range(n))
    def find(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    def union(a, b): par[find(a)] = find(b)
    first = {}
    for i, k in enumerate(pid): union(i, first.setdefault(k, i))                    # (a) photo
    fe = {}
    for i, f in enumerate(df): union(i, fe.setdefault(f[0], i))                     # (b) exact
    H = np.stack([np.unpackbits(f[1])[:63] for f in df]).astype(np.float32) * 2 - 1
    S = np.stack([f[2] for f in df]).astype(np.float32)
    nc = 0
    for i0 in range(0, n, 1024):                                                    # (c) near
        d = (63 - H[i0:i0 + 1024] @ H.T) / 2
        for i, j in zip(*np.nonzero(d <= 8)):
            i += i0
            if j > i and np.abs(S[i] - S[j]).mean() <= 12: union(i, j); nc += 1
    groups = collections.defaultdict(list)
    for i in range(n): groups[find(i)].append(i)
    gsrc = {g: collections.Counter(src[i] for i in m).most_common(1)[0][0] for g, m in groups.items()}
    target = collections.Counter(src[i] for i, (sp, _) in enumerate(disk) if sp == "test")
    part = {}
    rng = random.Random(20261209)
    for s in sorted(target):
        gs = sorted(g for g in groups if gsrc[g] == s); rng.shuffle(gs)
        cnt = 0
        for g in gs:
            if cnt >= target[s]: break
            part[g] = "test"; cnt += len(groups[g])
    rest = sorted(g for g in groups if g not in part); random.Random(12345).shuffle(rest)
    cnt = 0
    for g in rest:
        if cnt < 100: part[g] = "val"; cnt += len(groups[g])
        else: part[g] = "train"
    role = {i: part[find(i)] for i in range(n)}
    # residual check: pHash <= 10 pairs across parts
    resid = collections.Counter()
    for i0 in range(0, n, 1024):
        d = (63 - H[i0:i0 + 1024] @ H.T) / 2
        for i, j in zip(*np.nonzero(d <= 10)):
            i += i0
            if j > i and role[i] != role[j]: resid["-".join(sorted([role[i], role[j]]))] += 1
    for sp in ("train", "val", "test"):
        for k in ("images", "masks"): os.makedirs(f"{OUT}/{sp}/{k}")
    rows = []
    for i, (sp, f) in enumerate(disk):
        new = f"{sp}_{f}"   # original split prefix keeps names unique
        for k in ("images", "masks"):
            os.symlink(f"{DISK}/{sp}/{k}/{f}", f"{OUT}/{role[i]}/{k}/{new}")
        rows.append(dict(file=new, official_split=sp, part=role[i], source=src[i], photo=pid[i], group=find(i)))
    with open(f"{OUT}/split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sizes = collections.Counter(role.values())
    alloc = collections.defaultdict(collections.Counter)
    for i in range(n): alloc[src[i]][role[i]] += 1
    spans = sum(1 for g, m in groups.items() if len({role[i] for i in m}) > 1)
    summ = dict(rule="revision/2026-12-09_addendum_A_crackseg9k_photo_split.md", n=n, groups=len(groups),
                near_unions=nc, largest_group=max(len(m) for m in groups.values()),
                sizes=dict(pool=sizes["train"], R=sizes["val"], test=sizes["test"]),
                groups_spanning_parts=spans, residual_phash_le10_across_parts=dict(resid),
                test_from_official_test=sum(1 for i, (sp, _) in enumerate(disk) if sp == "test" and role[i] == "test"),
                source_allocation={s: dict(c) for s, c in sorted(alloc.items())})
    json.dump(summ, open(f"{OUT}/split.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
