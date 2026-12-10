#!/usr/bin/env python3
"""Do DeepCrack's photos appear in the deduplicated OmniCrack30k? (10 Dec 2026, audit only.)

The dedup manifest drops OmniCrack30k's own `DeepCrack` subset by name. This checks the subsets that remain.
Method = the CrackSeg9k / OmniCrack30k audits (pHash 63 bit + 64x64 grey difference; near = pHash <= 6 and
grey difference <= 12), made rotation/flip tolerant: every DeepCrack image is hashed in its 8 dihedral variants,
because OmniCrack30k ships DeepCrack transposed (384x544 vs 544x384). Originals are read on both sides.

Positive control: OmniCrack30k's `DeepCrack` subset (529 images, not in the dedup manifest). The check must find
nearly all of them, or its "no match" result on the dedup set means nothing.
Not covered: crops or partial views (whole-image hashes only)."""
import argparse, collections, csv, glob, hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neardup_crackseg9k import N, _D

MAN = "/home3/vzcl68/Code/Federated_Learning/manifests/omnicrack30k_9kformat.csv"
OC = "/home3/vzcl68/Datasets/OmniCrack30k/images"
DC = "/home3/vzcl68/Datasets/DeepCrack"
REPO = "/home3/vzcl68/Code/Active_Learning_Benchmarking"
CACHE = "/home3/vzcl68/Datasets/OmniCrack30k_cache256"
T = Image.Transpose
VARIANTS = [None, T.ROTATE_90, T.ROTATE_180, T.ROTATE_270, T.FLIP_LEFT_RIGHT, T.FLIP_TOP_BOTTOM, T.TRANSPOSE, T.TRANSVERSE]


def feat_img(im):
    g = np.asarray(im.convert("L").resize((N, N), Image.BILINEAR), np.float64)
    c = (_D @ g @ _D.T)[:8, :8].flatten()[1:]
    bits = (c > np.median(c)).astype(np.float32) * 2 - 1
    small = np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), np.float32)
    return bits, small


def feat_path(path):
    im = Image.open(path).convert("RGB")
    return (hashlib.md5(np.asarray(im).tobytes()).hexdigest(), *feat_img(im))


def feat_variants(path):
    im = Image.open(path).convert("RGB")
    return [feat_img(im if v is None else im.transpose(v)) for v in VARIANTS]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    # OmniCrack30k dedup set, with the revision roles (pool / R / test) as the runs build them
    sys.path.insert(0, REPO)
    from src.data_modules.omnicrack30k import OmniCrack30kDataset
    role = {}
    for sp, name in (("train", "pool"), ("val", "R"), ("test", "test")):
        for r in OmniCrack30kDataset(MAN, sp, 256, val_count=100, val_seed=12345, cache_dir=CACHE).rows:
            role[r["stem"]] = name
    man = list(csv.DictReader(open(MAN)))
    oc = [(r["stem"], r["source"], role.get(r["stem"], "unused_" + r["split"]), r["image_path"]) for r in man]
    ctrl = [(os.path.basename(p), "DeepCrack(control)", "control", p) for p in sorted(glob.glob(f"{OC}/*/DeepCrack_*"))]
    dc = [(f"{sp}/{os.path.basename(p)}", sp, p) for sp in ("train", "test")
          for p in sorted(glob.glob(f"{DC}/{sp}/*")) if p.lower().endswith((".jpg", ".png"))]
    print("OmniCrack30k dedup", len(oc), collections.Counter(x[2] for x in oc))
    print("control", len(ctrl), "DeepCrack", len(dc), collections.Counter(x[1] for x in dc))

    with Pool(a.workers) as p:
        fo = p.map(feat_path, [x[3] for x in oc + ctrl], chunksize=64)
        fd = p.map(feat_variants, [x[2] for x in dc], chunksize=8)
    allo = oc + ctrl
    HO = np.stack([f[1] for f in fo]); SO = np.stack([f[2] for f in fo])
    V = len(VARIANTS)
    HD = np.stack([fv[k][0] for fv in fd for k in range(V)]); SD = np.stack([fv[k][1] for fv in fd for k in range(V)])
    ham = (63 - HD @ HO.T) / 2                                   # (len(dc)*V, len(allo))

    rows = []
    for i in range(len(dc)):
        h = ham[i * V:(i + 1) * V]                               # variants x OC
        best_v = h.argmin(0); hmin = h.min(0)
        for j in np.nonzero(hmin <= 10)[0]:
            v = int(best_v[j]); pix = float(np.abs(SD[i * V + v] - SO[j]).mean())
            rows.append(dict(deepcrack=dc[i][0], dc_split=dc[i][1], oc=allo[j][0], oc_source=allo[j][1], oc_role=allo[j][2],
                             variant=v, phash=int(round(hmin[j])), pixdiff=round(pix, 2), near=bool(hmin[j] <= 6 and pix <= 12)))
    rows.sort(key=lambda r: (r["oc_role"] == "control", r["phash"], r["pixdiff"]))
    if rows:
        with open(f"{a.out}/pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    near = [r for r in rows if r["near"]]
    nc = [r for r in near if r["oc_role"] == "control"]; nd = [r for r in near if r["oc_role"] != "control"]
    summ = dict(
        deepcrack_images=len(dc), oc_dedup_images=len(oc), control_images=len(ctrl),
        control_found=len({r["oc"] for r in nc}), control_found_share=round(len({r["oc"] for r in nc}) / max(1, len(ctrl)), 4),
        control_variant_used=dict(collections.Counter(r["variant"] for r in nc)),
        dedup_near_pairs=len(nd),
        dedup_near_by_role=dict(collections.Counter(r["oc_role"] for r in nd)),
        dedup_near_by_source=dict(collections.Counter(r["oc_source"] for r in nd)),
        deepcrack_images_with_a_near_copy_in_dedup=dict(collections.Counter(r["dc_split"] for r in {r["deepcrack"]: r for r in nd}.values())),
        dedup_pairs_phash_le10=sum(1 for r in rows if r["oc_role"] != "control"),
        dedup_by_band={f"phash<={t}": sum(1 for r in rows if r["oc_role"] != "control" and r["phash"] <= t) for t in (0, 2, 4, 6, 8, 10)})
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))

    from PIL import ImageDraw
    def sheet(sel, name, title):
        sel = sel[:24]
        if not sel: return
        S = 160; W = Image.new("RGB", (4 * S * 2 + 30, 20 + ((len(sel) + 3) // 4) * (S + 28)), "white")
        dr = ImageDraw.Draw(W); dr.text((4, 4), title, fill="black")
        dcp = {x[0]: x[2] for x in dc}; ocp = {x[0]: x[3] for x in allo}
        for k, r in enumerate(sel):
            x = (k % 4) * (2 * S + 10); y = 20 + (k // 4) * (S + 28)
            im = Image.open(dcp[r["deepcrack"]]).convert("RGB"); v = VARIANTS[r["variant"]]
            W.paste((im if v is None else im.transpose(v)).resize((S, S)), (x, y))
            W.paste(Image.open(ocp[r["oc"]]).convert("RGB").resize((S, S)), (x + S, y))
            dr.text((x + 2, y + S + 2), f"{r['dc_split']} vs {r['oc_source']}/{r['oc_role']} h{r['phash']} px{r['pixdiff']}", fill="black")
        W.save(f"{a.out}/{name}")
    sheet(nd, "sheet_near_in_dedup.png", "DeepCrack vs OmniCrack30k dedup: near copies")
    sheet([r for r in rows if r["oc_role"] != "control" and not r["near"]], "sheet_closest_not_counted_dedup.png",
          "DeepCrack vs OmniCrack30k dedup: closest pairs NOT counted")
    sheet(nc[::max(1, len(nc) // 24)], "sheet_control_sample.png", "Positive control: DeepCrack vs OmniCrack30k's DeepCrack subset")


if __name__ == "__main__":
    main()
