#!/usr/bin/env python3
"""Structural checks on revision result JSONs (no metric is compared here).

  V1 every AL arm of one dataset+seed starts from the same initial labelled set
  V2 every AL arm has the same main-model update count (oracle updates listed apart)
  V3 every run has a test curve point per cycle and final_model == "last"
  V4 labels: final labelled counts; sched's budgets equal dyn_rl's
  V5 R size recorded and equal across arms
Usage: python scripts/revision/check_runs.py <results root> [--prefix rv_]
"""
import argparse, glob, json, os, collections

ap = argparse.ArgumentParser()
ap.add_argument("root"); ap.add_argument("--prefix", default="rv_")
a = ap.parse_args()
runs = {}
for p in sorted(glob.glob(os.path.join(a.root, "**", a.prefix + "*.json"), recursive=True)):
    d = json.load(open(p)); c, h = d["config"], d["history"]
    key = (c["dataset"], c["seed"])
    arm = c["experiment_name"][len(a.prefix):].split(f"{c['dataset']}_", 1)[1].rsplit("_s", 1)[0]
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
    if len(set(Rs.values())) != 1: bad(f"V5 R sizes differ: {Rs}")
    else: print(f"  V5 ok: R = {next(iter(Rs.values()))}")
    for k, (_, _, h) in sorted(arms.items()):
        print(f"    {k:10s} final test F1 {h['final_test_metrics'].get('f1', float('nan')):.4f}  "
              f"curve {[round(x,3) for x in h.get('test_curve_f1', [])]}")
print("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
