#!/usr/bin/env python3
"""Checks for make_cs_redundancy.py (addendum C, section 3).

Default: two small test builds (--limit-copies 12) in a temp folder, which check determinism, copy geometry and
nesting. With --built DIR (the real data folder): check the real build (sizes, nesting, source mix, groups,
copies against their recorded parameters, manifest md5s).
"""
import argparse, collections, csv, hashlib, json, os, subprocess, sys, tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import make_cs_redundancy as R  # noqa: E402

DATA = os.path.expanduser("~/Datasets")


def files_md5(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if not os.path.islink(p):
                out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def check_base(split_csv):
    order = R.base_set(split_csv)
    assert len(order) == R.N_BASE
    assert len({r["group"] for r in order}) == R.N_BASE, "two originals from one photo group"
    tot = collections.Counter(r["source"] for r in order)
    for m in R.LEVELS:
        k = R.N_BASE // m
        got = collections.Counter(r["source"] for r in order[:k])
        for s, n in tot.items():
            assert abs(got[s] - n * k / R.N_BASE) <= 1.0 + 1e-9, (m, s, got[s], n * k / R.N_BASE)
    assert [r["file"] for r in R.base_set(split_csv)] == [r["file"] for r in order], "base set not deterministic"
    rows = list(csv.DictReader(open(split_csv)))
    other = {r["group"] for r in rows if r["part"] in ("val", "test")}
    assert not ({r["group"] for r in order} & other), "a B5 original shares a photo group with R or test"
    return order


def check_build(data, limit=None):
    tag = R.TAG
    build = json.load(open(f"{data}/{tag}_build.json"))
    params = {p["file"]: p for p in json.load(open(f"{data}/{tag}_files/copy_params.json"))}
    prev = None
    for m in R.LEVELS:
        out = f"{data}/{tag}_m{m}"
        man = list(csv.DictReader(open(f"{out}/manifest.csv")))
        n_orig = min(R.N_BASE // m, limit or R.N_BASE)
        assert len(man) == n_orig * m, (m, len(man))
        assert sorted(os.listdir(f"{out}/train/images")) == sorted(r["file"] for r in man)
        assert sorted(os.listdir(f"{out}/train/masks")) == sorted(r["file"] for r in man)
        for r in man:
            assert os.path.exists(f"{out}/train/images/{r['file']}"), r  # symlink resolves
        assert os.path.isdir(f"{out}/val/images") and os.path.isdir(f"{out}/test/images")
        assert hashlib.md5(open(f"{out}/manifest.csv", "rb").read()).hexdigest() == \
            build["levels"][str(m)]["manifest_md5"]
        assert json.load(open(f"{out}/split.json"))["sizes"]["pool"] == len(man)
        origs = {r["original"] for r in man}
        if prev is not None:
            assert origs <= prev, "originals not nested"
        prev = origs
    # copies against their recorded parameters (independent of make_copy): mask = crop, nearest resize, flip
    fd = f"{data}/{tag}_files"
    checked = 0
    for f, p in sorted(params.items())[:: max(1, len(params) // 60)]:
        u = f.split("_")[0]
        mask0 = Image.open(f"{fd}/masks/{u}_c0.png").convert("L")
        exp = mask0.crop(tuple(p["box"])).resize(mask0.size, Image.NEAREST)
        if p["flip"]:
            exp = exp.transpose(Image.FLIP_LEFT_RIGHT)
        got = Image.open(f"{fd}/masks/{f}")
        assert np.array_equal(np.array(exp), np.array(got)), f
        img0 = Image.open(f"{fd}/images/{u}_c0.png").convert("RGB")
        im, mk, p2 = R.make_copy(img0, mask0, int(u[1:]), int(f.split("_c")[1][:-4]))
        assert p2["box"] == tuple(p["box"]) or list(p2["box"]) == p["box"]
        assert np.array_equal(np.array(im), np.array(Image.open(f"{fd}/images/{f}").convert("RGB"))), f
        checked += 1
    return checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--built", default=None, help="data folder holding a real build")
    a = ap.parse_args()
    split_csv = f"{DATA}/{R.SPLIT}/split.csv"
    order = check_base(split_csv)
    print(f"base set ok: {len(order)} originals, one per photo group, source mix within 1 at every level")
    if a.built:
        n = check_build(a.built)
        print(f"real build ok: sizes, nesting, symlinks, manifest md5s; {n} copies re-derived")
        return
    script = os.path.join(os.path.dirname(HERE), "make_cs_redundancy.py")
    with tempfile.TemporaryDirectory() as t:
        roots = []
        for k in (1, 2):
            d = f"{t}/d{k}"; os.makedirs(d)
            os.symlink(f"{DATA}/{R.SPLIT}", f"{d}/{R.SPLIT}")
            subprocess.run([sys.executable, "-I", script, "--data", d, "--limit-copies", "12"], check=True,
                           stdout=subprocess.DEVNULL)
            roots.append(d)
        n = check_build(roots[0], limit=12)
        a1 = files_md5(f"{roots[0]}/{R.TAG}_files"); a2 = files_md5(f"{roots[1]}/{R.TAG}_files")
        assert a1 == a2 and len(a1) > 0, "two builds differ"
        for m in R.LEVELS:
            assert open(f"{roots[0]}/{R.TAG}_m{m}/manifest.csv").read() == \
                open(f"{roots[1]}/{R.TAG}_m{m}/manifest.csv").read()
        r = subprocess.run([sys.executable, "-I", script, "--data", roots[0], "--limit-copies", "12"],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "refusing to overwrite" in (r.stdout + r.stderr)
    print(f"test builds ok: identical bytes twice ({len(a1)} files), {n} copies re-derived, nesting, "
          f"refuses to overwrite")
    print("ALL PASS")


if __name__ == "__main__":
    main()
