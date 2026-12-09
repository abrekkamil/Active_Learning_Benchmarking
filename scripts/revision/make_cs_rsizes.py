#!/usr/bin/env python3
"""Group B2 (R-size sweep), CrackSeg9k photo split: R folders of exactly 25/50/100/200 images.
Group order as in addendum A step 3 (non-test groups sorted, shuffled with seed 12345). The R block
is the whole groups covering the first 200 images; R_k = the first k images of that block in group
order (files sorted within a group), so sizes are nested. Images of the block not in R_k are unused.
The pool is the same for every size: all non-test groups after the block. Test is unchanged.
Checks first that the order reproduces the existing R (>= 100) exactly. Never overwrites."""
import collections, csv, json, os, random, sys
SRC = os.path.expanduser("~/Datasets/crackseg9k_photosplit_20261209")
rows = list(csv.DictReader(open(f"{SRC}/split.csv")))
groups = collections.defaultdict(list)
for r in rows: groups[int(r["group"])].append(r)
rest = sorted(g for g, m in groups.items() if m[0]["part"] != "test")
random.Random(12345).shuffle(rest)
def prefix(k):
    out, cnt = [], 0
    for g in rest:
        if cnt >= k: break
        out.append(g); cnt += len(groups[g])
    return out
r100 = {r["file"] for g in prefix(100) for r in groups[g]}
cur = {r["file"] for r in rows if r["part"] == "val"}
if r100 != cur: sys.exit(f"order does not reproduce R: {len(r100)} vs {len(cur)}")
r200 = set(prefix(200))
pool = [r for g in rest if g not in r200 for r in groups[g]]
block = [r for g in prefix(200) for r in sorted(groups[g], key=lambda r: r["file"])]
test = [r for r in rows if r["part"] == "test"]
summ = {}
for k in (25, 50, 100, 200):
    out = f"{SRC}_R{k}"
    if os.path.exists(out): sys.exit(f"refusing to overwrite {out}")
    R = block[:k]
    for part, items in (("train", pool), ("val", R), ("test", test)):
        for sub in ("images", "masks"):
            os.makedirs(f"{out}/{part}/{sub}")
            for r in items:
                src = os.readlink(f"{SRC}/{r['part']}/{sub}/{r['file']}")
                os.symlink(src, f"{out}/{part}/{sub}/{r['file']}")
    summ[k] = dict(R=len(R), pool=len(pool), test=len(test), folder=out)
    json.dump(dict(rule="revision/2026-12-09_preregistration_groupB (B2); addendum A step 3 order", **summ[k]),
              open(f"{out}/split_rsize.json", "w"), indent=1)
assert all(set(r["file"] for r in block[:a]) <= set(r["file"] for r in block[:b])
           for a, b in ((25, 50), (50, 100), (100, 200)))
assert not ({r["file"] for r in block} & {r["file"] for r in pool + test})
print(json.dumps(summ, indent=1))
