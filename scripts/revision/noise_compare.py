#!/usr/bin/env python3
"""Read the cross-cluster noise check (revision/2026-12-09_noise_check.md). Descriptive."""
import glob, json, os
B = "/home3/vzcl68/Code/Active_Learning_Benchmarking/results"
def load(pat):
    h = sorted(glob.glob(pat, recursive=True))
    if len(h) != 1: raise SystemExit(f"{len(h)} files for {pat}")
    return json.load(open(h[0]))["history"], h[0]
out = {}
for arm in ("random", "fixed_rl"):
    runs = {"original NCC": load(f"{B}/revision_2026-12/deepcrack/**/rv_deepcrack_{arm}_s42_*.json"),
            "repeat NCC": load(f"{B}/revision_noise/**/nz_deepcrack_{arm}_s42_repNCC_*.json"),
            "Hamilton8": load(f"{B}/revision_noise_ham/**/nz_deepcrack_{arm}_s42_repHAM_*.json")}
    o = runs["original NCC"][0]; res = {}
    for k, (h, p) in runs.items():
        c = h["test_curve_f1"]
        res[k] = dict(final_f1=round(h["final_test_metrics"]["f1"], 4), mean_f1_c1_8=round(sum(c[1:]) / len(c[1:]), 4),
                      same_initial=h["initial_labeled"] == o["initial_labeled"],
                      same_picks_per_cycle=[sorted(map(str, a)) == sorted(map(str, b))
                                           for a, b in zip(h["selected_samples"], o["selected_samples"])],
                      curve=[round(x, 4) for x in c],
                      file=os.path.relpath(p, B))
    for k in ("repeat NCC", "Hamilton8"):
        res[k]["diff_final_vs_original"] = round(res[k]["final_f1"] - res["original NCC"]["final_f1"], 4)
        res[k]["diff_mean_vs_original"] = round(res[k]["mean_f1_c1_8"] - res["original NCC"]["mean_f1_c1_8"], 4)
    out[arm] = res
json.dump(out, open(f"{B}/revision_noise/noise_check_v2.json", "w"), indent=1)
for arm, res in out.items():
    print(arm)
    for k, v in res.items(): print(f"  {k:13s}", {x: y for x, y in v.items() if x not in ('file', 'curve')})
