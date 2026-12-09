#!/usr/bin/env python3
"""Photo-level leakage in CrackSeg9k's official train/test split (reads the manifest only).
Many sources are crops of larger photos; the crop name keeps the photo id. A test image
whose photo also gives train crops is 'photo-leaked' even when no crop is a near-duplicate.
Manifest split = disk split for every image that is not an exact copy of another (checked
on 1,459 images in the near-duplicate audit, 9 Dec)."""
import csv, collections, json, re, sys
MAN = "/home3/vzcl68/Code/Federated_Learning/manifests/crackseg9k_manifest.csv"
def photo(src, stem):
    s = stem
    if src == "Crack500":   return re.sub(r"_\d+_\d+$", "", s)
    if src == "GAPS384":    return re.sub(r"_\d+_\d+$", "", s)
    if src == "Rissbilder": return re.search(r"9S6A\d+", s).group(0)
    if src == "Volker":     return re.search(r"DSC\d+", s).group(0)
    if src == "DeepCrack":  return s.rsplit("-", 1)[0]
    if src == "SDNET2018":  return re.sub(r"_\d+$", "", s)
    if src == "Masonry":    return "_".join(s.split("_")[:2])
    return s  # CFD, Ceramic, CrackTree200: one image per photo
def main():
    rows = list(csv.DictReader(open(MAN)))
    out = {}
    for src in sorted({r["source"] for r in rows}):
        rr = [r for r in rows if r["source"] == src]
        sp = collections.defaultdict(set)
        for r in rr: sp[photo(src, r["stem"])].add(r["split"])
        shared = {p for p, s in sp.items() if len(s) == 2}
        test = [r for r in rr if r["split"] == "test"]
        leak = sum(photo(src, r["stem"]) in shared for r in test)
        out[src] = dict(images=len(rr), photos=len(sp), photos_in_both=len(shared), test_images=len(test),
                        test_images_from_a_train_photo=leak, pct=round(100 * leak / max(1, len(test)), 1))
    tot_t = sum(v["test_images"] for v in out.values()); tot_l = sum(v["test_images_from_a_train_photo"] for v in out.values())
    out["ALL"] = dict(test_images=tot_t, test_images_from_a_train_photo=tot_l, pct=round(100 * tot_l / tot_t, 1))
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for k, v in out.items(): print(k, v)


if __name__ == "__main__":
    main()
