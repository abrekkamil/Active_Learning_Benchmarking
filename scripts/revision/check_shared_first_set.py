#!/usr/bin/env python3
"""Addendum E check (CPU): a run that computes or loads the shared first set is bit-identical to a run without it.

For each arm: run the original code (this repo) three times on the same data and config:
  A  initial_set_dir unset (old behaviour)
  B  initial_set_dir set, folder empty  -> computes the set and writes it
  C  initial_set_dir set, same folder   -> loads the set
and compare picks, budgets, losses, R scores, test curves, per-image counts and rewards (tolerance 0).
Uses crack-al-bench (CRACKAL_REPO) only for its fake-data maker and comparer.

  python scripts/revision/check_shared_first_set.py --out <new folder> [--fake | --data ~/Datasets/DeepCrack] \
      --arms random fixed_rl
"""
import argparse
import json
import os
import sys

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CR = os.path.expanduser(os.environ.get("CRACKAL_REPO", "~/Code/crack-al-bench"))
sys.path.insert(0, os.path.join(CR, "tools"))
sys.path.insert(0, CR)
import compare_with_original as cw  # noqa: E402
from crackal.compare import compare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--data")
    ap.add_argument("--arms", nargs="+", default=["random", "fixed_rl"])
    ap.add_argument("--img-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(os.path.join(out, "report.json")):
        raise SystemExit(f"{out} already has a report (never overwritten)")
    os.makedirs(os.path.join(out, "configs"), exist_ok=True)
    ns = argparse.Namespace(original=R, dataset="deepcrack", manifest=None, cache=None, img_size=a.img_size,
                            cycles=2, warmup=3, steps=3, oracle_epochs=1, workers=0, val_count=0, initial=0,
                            query=0, threads=a.threads)
    if a.fake:
        from crackal.synthetic import make_deepcrack_like
        data = make_deepcrack_like(os.path.join(out, "fake_data"), n_train=30, n_test=8, size=a.img_size)
        ns.val_count, ns.initial, ns.query = 6, 6, 3
    else:
        data = os.path.abspath(os.path.expanduser(a.data))
    sets = os.path.join(out, "initial_sets")
    report, ok_all = {"data": data, "arms": {}}, True
    for arm in a.arms:
        res = {}
        for tag, isd in (("A_none", ""), ("B_compute", sets), ("C_load", sets)):
            c = cw.small_config(arm, 42, data, out, ns)
            c["experiment_name"] = f"se_{arm}_{tag}"
            c.pop("initial_set_dir", None)
            if isd:
                c["initial_set_dir"] = isd
            res[tag] = cw.run_original(c, ns, out)[0]
        src = {t: json.load(open(p))["history"].get("initial_set_source") for t, p in res.items()}
        lines = []
        ok = compare(res["A_none"], res["B_compute"], tol=0.0, out=lines.append)
        ok &= compare(res["A_none"], res["C_load"], tol=0.0, out=lines.append)
        # the first arm in the folder computes the set; later arms (same pool) load it, as intended
        want_b = "computed" if arm == a.arms[0] else "loaded"
        ok &= src["A_none"] is None and (src["B_compute"] or {}).get("how") == want_b \
            and (src["C_load"] or {}).get("how") == "loaded"
        ok_all &= ok
        print(f"== {arm}: {'IDENTICAL; set ' + src['B_compute']['how'] + ' then loaded' if ok else 'PROBLEM'} | sources {src}")
        report["arms"][arm] = {"ok": ok, "results": res, "sources": src, "details": lines}
    report["all_ok"] = ok_all
    json.dump(report, open(os.path.join(out, "report.json"), "w"), indent=2)
    print("ALL OK" if ok_all else "SOME CHECKS FAILED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
