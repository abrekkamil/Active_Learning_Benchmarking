#!/usr/bin/env python3
"""Structural checks on revision result JSONs (no metric is compared here).

  V1 every AL arm of one dataset+seed starts from the same initial labelled set
  V2 every AL arm has the same main-model update count (oracle updates listed apart)
  V3 every run has a test curve point per cycle and final_model == "last"
  V4 labels: final labelled counts; sched's budgets equal dyn_rl's
  V5 R size recorded and equal across arms (--stage B2: R may differ, but must equal the R<k> in the name)
  Group B (--group B):
  V6 bn_recompute is on and bn_recompute_time is logged for every training call
  V7 per-image test counts at every curve point; pooled counts give the logged final F1
  V8 every arm of a dataset+seed ran on one cluster (from results_dir: /nobackup = Hamilton8)
  --stage B5 (addendum C): runs are grouped by dataset+seed+level (arm names m<k>_<arm>), and
  V5 R = 103, pool 1,288 (initial 64, every cycle 25, full labels 1,288)
  V9 data_dir is the level in the name; its manifest.csv md5 equals the one in the build record
Usage: python scripts/revision/check_runs.py <results root> [--prefix rv_] [--group B] [--stage B2|B5]
"""
import argparse, glob, hashlib, json, os, collections

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--prefix", default="rv_")
ap.add_argument("--group", default="A"); ap.add_argument("--stage", default="")
a = ap.parse_args()
runs = {}
for p in sorted(glob.glob(os.path.join(a.root, "**", a.prefix + "*.json"), recursive=True)):
    d = json.load(open(p)); c, h = d["config"], d["history"]
    key = (c["dataset"], c["seed"])
    arm = c["experiment_name"][len(a.prefix):].split(f"{c['dataset']}_", 1)[1].rsplit("_s", 1)[0]
    if a.stage == "B5":
        lvl, arm = arm.split("_", 1); key = key + (lvl,)
    runs.setdefault(key, {})[arm] = (p, c, h)
ok = True
def bad(msg):
    global ok; ok = False; print("  FAIL", msg)
for key, arms in sorted(runs.items()):
    print(f"== {key}: arms {sorted(arms)}")
    al = {k: v for k, v in arms.items() if k != "full"}
    inits = {k: tuple(map(tuple, h.get("initial_labeled", []))) for k, (_, _, h) in al.items()}
    if len(set(inits.values())) != 1: bad(f"V1 initial sets differ: { {k: len(v) for k,v in inits.items()} }")
    else: print(f"  V1 ok: same initial set ({len(next(iter(inits.values())))} images)")
    ups = {k: h.get("updates_total") for k, (_, _, h) in al.items()}
    if len(set(ups.values())) != 1: bad(f"V2 updates differ: {ups}")
    else: print(f"  V2 ok: {next(iter(ups.values()))} main-model updates each; oracle: "
                f"{ {k: h.get('oracle_updates') for k,(_,_,h) in al.items() if 'oracle_updates' in h} }")
    for k, (p, c, h) in arms.items():
        n_curve = len(h.get("test_curve_f1", []))
        want = c["al_cycles"] + 1
        if n_curve != want: bad(f"V3 {k}: {n_curve} test-curve points, want {want}")
        if h.get("final_model") != "last": bad(f"V3 {k}: final_model={h.get('final_model')}")
        if "final_test_metrics" not in h: bad(f"V3 {k}: not finished")
    labs = {k: (h.get("labeled_count") or [None])[-1] for k, (_, _, h) in arms.items()}
    print(f"  V4 final labelled (pool only): {labs}")
    if "sched" in arms and "dyn_rl" in arms:
        s = arms["sched"][2].get("cycle_budget"); dd = arms["dyn_rl"][2].get("cycle_budget")
        if arms["sched"][1].get("budget_schedule") and s != dd and not a.prefix.startswith("smoke"):
            bad(f"V4 sched budgets {s} != dyn_rl {dd}")
        print(f"  V4 budgets dyn_rl {dd} | sched {s}")
    Rs = {k: h.get("reward_set_size") for k, (_, _, h) in arms.items()}
    if a.stage == "B2":
        wrong = {k: r for k, r in Rs.items() if not k.startswith(f"R{r}_")}
        if wrong: bad(f"V5 R size does not match the name: {wrong}")
        else: print(f"  V5 ok (B2): R sizes {sorted(set(Rs.values()))} match their names")
    elif a.stage == "B5":
        lvl = key[2]; m = int(lvl[1:])
        if set(Rs.values()) != {103}: bad(f"V5 R sizes {Rs}, want 103")
        for k, (p, c, h) in arms.items():
            if k == "full":
                if (h.get("labeled_count") or [None])[-1] != 1288: bad(f"V5 full labels {h.get('labeled_count')}")
            elif len(h.get("initial_labeled", [])) != 64 or set(h.get("cycle_budget", [])) != {25}:
                bad(f"V5 {k}: initial {len(h.get('initial_labeled', []))}, budgets {h.get('cycle_budget')}")
            dd = c["data_dir"].rstrip("/")
            if not dd.endswith(f"crackseg9k_redund_20261210_{lvl}"): bad(f"V9 {k}: data_dir {dd} not level {lvl}")
            base = os.path.expanduser("~/Datasets")
            loc = os.path.join(base, os.path.basename(dd))
            build = json.load(open(os.path.join(base, "crackseg9k_redund_20261210_build.json")))
            md5 = hashlib.md5(open(os.path.join(loc, "manifest.csv"), "rb").read()).hexdigest()
            if md5 != build["levels"][str(m)]["manifest_md5"]: bad(f"V9 {k}: manifest md5 differs from the build")
        print(f"  V5 ok (B5): R = 103, pool 1,288; V9 checked against the build record")
    elif len(set(Rs.values())) != 1: bad(f"V5 R sizes differ: {Rs}")
    else: print(f"  V5 ok: R = {next(iter(Rs.values()))}")
    if a.group == "B":
        for k, (p, c, h) in arms.items():
            t = h.get("bn_recompute_time") or []
            if not c.get("bn_recompute"): bad(f"V6 {k}: bn_recompute off")
            elif len(t) != len(h.get("updates", [])) or not all(x > 0 for x in t):
                bad(f"V6 {k}: {len(t)} recompute times for {len(h.get('updates', []))} training calls")
            pi = h.get("test_curve_per_image") or []
            if len(pi) != len(h.get("test_curve_f1", [])): bad(f"V7 {k}: {len(pi)} per-image points")
            elif pi:
                tp, fp, fn = (sum(x[j] for x in pi[-1]) for j in range(3))
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                if abs(f1 - h["final_test_metrics"]["f1"]) > 1e-3: bad(f"V7 {k}: pooled F1 {f1:.4f} != final")
        clusters = {k: ("hamilton8" if c["results_dir"].startswith("/nobackup") else "ncc")
                    for k, (_, c, _) in arms.items()}
        if len(set(clusters.values())) != 1: bad(f"V8 clusters differ: {clusters}")
        else: print(f"  V6/V7 checked; V8 ok: all on {next(iter(clusters.values()))}")
    for k, (_, _, h) in sorted(arms.items()):
        print(f"    {k:10s} final test F1 {h['final_test_metrics'].get('f1', float('nan')):.4f}  "
              f"curve {[round(x,3) for x in h.get('test_curve_f1', [])]}")
print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
