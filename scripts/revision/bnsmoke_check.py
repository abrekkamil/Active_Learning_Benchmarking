"""Addendum B smoke check (revision/2026-12-09_addendum_B_bn_recompute.md), criteria 1-4.
Fetch first (add-only):
  rsync -a --ignore-existing --exclude checkpoints/ hamilton8:/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/revision_bnsmoke/ results/revision_bnsmoke_ham/
  rsync -a --ignore-existing hamilton8:/nobackup/vzcl68/alb/Active_Learning_Benchmarking/results/slurm_ham/ results/revision_2026-12_ham/slurm/
Writes results/revision_bnsmoke_ham/check.json and prints PASS/FAIL per criterion."""
import glob, json
def load(pat):
    f = sorted(glob.glob(pat, recursive=True)); assert f, pat
    h = json.load(open(f[-1])); return h.get("history", h), f[-1]
out = {}
for arm in ("random", "fixed_rl"):
    h, f = load(f"results/revision_bnsmoke_ham/**/bnsmoke_deepcrack_{arm}_s42_*.json")
    a, fa = load(f"results/revision_2026-12/deepcrack/**/rv_deepcrack_{arm}_s42_*.json")
    n_cyc = len(h["test_curve_f1"])
    r = dict(file=f, groupA=fa, test_f1=[round(x, 3) for x in h["test_curve_f1"]],
             groupA_test_f1=[round(x, 3) for x in a["test_curve_f1"]],
             final_f1=h.get("final_test_f1"), groupA_final_f1=a.get("final_test_f1"),
             bn_time=h.get("bn_recompute_time"))
    r["C1_finished_and_logged"] = bool(h.get("final_test_f1") is not None and r["bn_time"]
                                       and len(r["bn_time"]) == len(h["updates"]))
    r["C3_no_cycle_below_0.5"] = min(h["test_curve_f1"]) >= 0.5
    pi = h.get("test_curve_per_image")
    if pi:   # mechanics check for Group B's V7: pooled per-image counts give the logged final F1
        tp, fp, fn = (sum(x[k] for x in pi[-1]) for k in range(3))
        r["V7_per_image_f1"] = round(2 * tp / (2 * tp + fp + fn), 4)
        r["V7_matches_final_f1"] = abs(r["V7_per_image_f1"] - h["final_test_f1"][-1]) < 1e-3
        r["V7_points"] = len(pi)
    if arm == "random":
        same = [sorted(map(str, x)) == sorted(map(str, y)) for x, y in zip(h["selected_samples"], a["selected_samples"])]
        r["C2_same_picks_as_groupA"] = bool(all(same) and len(same) == len(a["selected_samples"]))
        diag = [json.load(open(p))["cycles"] for p in sorted(glob.glob("results/revision_diag/diag_deepcrack_random_s42_r*.json"))]
        ref = [sum(d[i]["bnfix_test"]["f1"] for d in diag) / len(diag) for i in range(min(len(d) for d in diag))]
        diff = [h["test_curve_f1"][i] - ref[i] for i in range(min(len(ref), n_cyc))]
        r["diag_bnfix_mean_test_f1"] = [round(x, 3) for x in ref]
        r["max_abs_diff_vs_diag"] = round(max(abs(x) for x in diff), 3)
        r["C4_close_to_diag_within_0.04"] = r["max_abs_diff_vs_diag"] <= 0.04
    out[arm] = r
    print(arm, {k: v for k, v in r.items() if k[:1] in "CV" or k in ("test_f1", "final_f1", "max_abs_diff_vs_diag")})
json.dump(out, open("results/revision_bnsmoke_ham/check.json", "w"), indent=1)
