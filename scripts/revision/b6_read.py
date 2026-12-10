#!/usr/bin/env python3
"""B6 reading (revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md, sections 3-6).

Inputs:
  run JSONs under --runs ROOT ... (recursive; prefix --prefix, default rvB_), e.g. results/revision_B_ham/B1 and B3;
  --masks DIR  b6_masks.py output (width edges, test ground-truth pixels, pool cost stats);
  --infer DIR  b6_infer.py output (<experiment>.json per run; part 4). Missing -> part 4 skipped.
Checks: W3 (ground-truth pixels = tp + fn of every logged entry), W4 (labelled sets), and W1/W2 as recorded by
b6_infer. A run that fails a check is reported and left out of every contrast.
Words (pre-registration section 8): "higher"/"lower" if the per-seed differences all have that sign AND the 95 %
bootstrap interval (1,000 resamples of test images, the same resample for every run; statistic averaged over seeds)
excludes 0; otherwise "no clear difference".
Output: <out>/b6_read.json and charts b6_perimage.png, b6_thin.png, b6_cost.png (never overwrites).
Usage: python scripts/revision/b6_read.py --runs ROOT [ROOT ...] --masks DIR [--infer DIR] --out DIR
"""
import argparse, glob, json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b6_lib as L  # noqa: E402

B, SEED = 1000, 20261210
T_ARMS = [("fixed_rl", "random"), ("dyn_rl", "random"), ("entropy", "random"), ("coreset", "random"),
          ("fixed_rl", "rand_filt")]
E_ARMS = ["fixed_rl", "dyn_rl", "entropy", "coreset", "rand_filt"]


def f1c(c):
    c = np.asarray(c, float)
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1e-9)


def word(point_by_seed, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    ps = np.array(point_by_seed)
    w = "higher" if (ps > 0).all() and lo > 0 else "lower" if (ps < 0).all() and hi < 0 else "no clear difference"
    return dict(mean=float(ps.mean()), per_seed=[round(float(x), 4) for x in ps], ci=[float(lo), float(hi)], word=w)


def load_runs(roots, prefix):
    runs = {}
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", prefix + "*.json"), recursive=True)):
            d = json.load(open(p)); c = d["config"]
            arm = c["experiment_name"][len(prefix):].split(f"{c['dataset']}_", 1)[1].rsplit("_s", 1)[0]
            runs[(c["dataset"], arm, int(c["seed"]))] = dict(path=p, config=c, history=d["history"])
    return runs


def labelled_sets(h):
    """Cumulative labelled pool indices per cycle (cycle 0 = initial set)."""
    cur = [tuple(x) for x in h["initial_labeled"]]; out = [list(cur)]
    for sel in h.get("selected_samples", []):
        cur = cur + [(s["source"], int(s["index"])) for s in sel]; out.append(list(cur))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--prefix", default="rvB_")
    ap.add_argument("--masks", required=True)
    ap.add_argument("--infer", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(f"{a.out}/b6_read.json"):
        sys.exit(f"refusing to overwrite {a.out}/b6_read.json")
    os.makedirs(a.out, exist_ok=True)
    runs = load_runs(a.runs, a.prefix)
    rng = np.random.default_rng(SEED)
    out = dict(rule="revision/2026-12-10_addendum_D_B6_perimage_thin_cost.md", checks={}, perimage={}, thin={},
               cost={}, excluded=[])
    by_ds = defaultdict(dict)
    for (ds, arm, s), r in runs.items():
        by_ds[ds][(arm, s)] = r
    for ds, rr in sorted(by_ds.items()):
        mk = json.load(open(f"{a.masks}/{ds}.json"))
        gt = np.array(mk["test"]["gt_pixels"]); n = len(gt)
        pool_len = np.array([c["length"] for c in mk["pool"]["cost"]])
        pool_px = np.array([c["pixels"] for c in mk["pool"]["cost"]])
        pool_cmp = np.array([c["components"] for c in mk["pool"]["cost"]])
        pool_emp = np.array([c["empty"] for c in mk["pool"]["cost"]])
        good = {}
        for (arm, s), r in sorted(rr.items()):
            h = r["history"]; probs = []
            for ci, pi in enumerate(h.get("test_curve_per_image", [])):
                if len(pi) != n or any(t + fn != g for (t, _, fn), g in zip(pi, gt)):
                    probs.append(f"W3 cycle {ci}"); break
            if not h.get("test_curve_per_image"):
                probs.append("no per-image counts")
            sets = labelled_sets(h) if arm != "full" else None
            if sets is not None:
                for ci, st in enumerate(sets):
                    idx = [i for _, i in st]
                    if (len(st) != h["labeled_count"][ci] or len(set(st)) != len(st)
                            or any(src != "train" for src, _ in st) or max(idx) >= len(pool_len)):
                        probs.append(f"W4 cycle {ci}"); break
            inf = None
            if a.infer:
                p = f"{a.infer}/{r['config']['experiment_name']}.json"
                if os.path.exists(p):
                    inf = json.load(open(p))
                    if not (inf["W1"].startswith("ok") and inf["W2"] == "ok"):
                        probs.append(f"W1/W2: {inf['W1']} | {inf['W2']}")
                else:
                    probs.append("no inference output")
            out["checks"][r["config"]["experiment_name"]] = probs or "ok"
            if probs:
                out["excluded"].append(r["config"]["experiment_name"]); continue
            good[(arm, s)] = dict(h=h, sets=sets, inf=inf)
        arms = sorted({k[0] for k in good}); seeds = sorted({k[1] for k in good})
        crack = gt > 0
        # ---- part 3: per-image F1 (descriptive)
        P = {}
        for arm in arms:
            f_all, fa, ffp = [], [], []
            for s in seeds:
                if (arm, s) not in good: continue
                c = np.array(good[(arm, s)]["h"]["test_curve_per_image"][-1])
                f_all.append(f1c(c[crack])); fa.append(c[~crack, 1] > 0); ffp.append(c[~crack, 1])
            f = np.concatenate(f_all)
            q = np.percentile(f, [25, 50, 75]) if len(f) else [np.nan] * 3
            P[arm] = dict(median=float(q[1]), iqr=[float(q[0]), float(q[2])], share_below_0_1=float((f < 0.1).mean()),
                          n_crack_images=int(crack.sum()), n_empty_images=int((~crack).sum()),
                          false_alarm_share=float(np.concatenate(fa).mean()) if (~crack).any() else None,
                          false_px_median=float(np.median(np.concatenate(ffp))) if (~crack).any() else None)
            if arm != "random" and all((("random", s) in good) == ((arm, s) in good) for s in seeds):
                d = np.concatenate([f1c(np.array(good[(arm, s)]["h"]["test_curve_per_image"][-1])[crack]) -
                                    f1c(np.array(good[("random", s)]["h"]["test_curve_per_image"][-1])[crack])
                                    for s in seeds if (arm, s) in good])
                P[arm]["vs_random"] = dict(median_diff=float(np.median(d)), share_higher=float((d > 0).mean()),
                                           share_lower=float((d < 0).mean()))
        out["perimage"][ds] = P
        idx = rng.integers(0, n, size=(B, n))
        # ---- part 4: thin cracks
        if a.infer and any(g["inf"] is not None for g in good.values()):
            TH = {k: np.array(g["inf"]["thin"]) for k, g in good.items() if g["inf"] is not None}  # n x 3 x 2
            def rec(arr, sel, b):
                t = arr[sel].sum(0); return t[b, 1] / max(t[b, 0], 1)
            T = dict(width_edges=mk["test"]["width_edges"], recall={}, cldice={}, contrasts={})
            for arm in arms:
                T["recall"][arm] = {L.BINS[b]: float(np.mean([rec(TH[(arm, s)], slice(None), b) for s in seeds
                                                             if (arm, s) in TH])) for b in range(3)}
                T["cldice"][arm] = float(np.mean([L.cldice(np.array(good[(arm, s)]["inf"]["cldice"]).sum(0).tolist())
                                                  for s in seeds if (arm, s) in TH]))
            for A, Bm in T_ARMS + [(x, "full") for x in arms if x != "full"]:
                ss = [s for s in seeds if (A, s) in TH and (Bm, s) in TH]
                if not ss or A == Bm: continue
                pt = [rec(TH[(A, s)], slice(None), 0) - rec(TH[(Bm, s)], slice(None), 0) for s in ss]
                bt = [np.mean([rec(TH[(A, s)], ix, 0) - rec(TH[(Bm, s)], ix, 0) for s in ss]) for ix in idx]
                T["contrasts"][f"T{'3' if Bm == 'full' else '1'} thin: {A} - {Bm}"] = word(pt, bt)
                if Bm == "random":
                    g2 = lambda ix, s: ((rec(TH[(A, s)], ix, 0) - rec(TH[(Bm, s)], ix, 0)) -
                                        (rec(TH[(A, s)], ix, 2) - rec(TH[(Bm, s)], ix, 2)))
                    T["contrasts"][f"T2 thin-wide: {A} - {Bm}"] = word([g2(slice(None), s) for s in ss],
                                                                       [np.mean([g2(ix, s) for s in ss]) for ix in idx])
            for k in [k for k in T["contrasts"] if k.startswith("T3")]:
                T["contrasts"][k]["word"] += " (descriptive)"
            out["thin"][ds] = T
        # ---- part 5: annotation-cost proxy
        C = dict(per_arm={}, E1={}, E2={})
        for arm in arms:
            if arm == "full": continue
            rows = []
            for s in seeds:
                if (arm, s) not in good: continue
                sets = good[(arm, s)]["sets"]
                ii = [np.array([i for _, i in st]) for st in sets]
                rows.append(dict(seed=s, images=[len(x) for x in ii], length=[int(pool_len[x].sum()) for x in ii],
                                 pixels=[int(pool_px[x].sum()) for x in ii], components=[int(pool_cmp[x].sum()) for x in ii],
                                 empty=[int(pool_emp[x].sum()) for x in ii]))
            C["per_arm"][arm] = rows
        for A in E_ARMS:
            ss = [s for s in seeds if (A, s) in good and ("random", s) in good]
            if not ss: continue
            def e1(s, ix):
                LA = C["per_arm"][A][[r["seed"] for r in C["per_arm"][A]].index(s)]["length"][-1]
                rr_ = C["per_arm"]["random"][[r["seed"] for r in C["per_arm"]["random"]].index(s)]
                cyc = [np.array(pi)[ix].sum(0) for pi in good[("random", s)]["h"]["test_curve_per_image"]]
                fr = L.interp_f1(LA, rr_["length"], cyc)
                fa = f1c(np.array(good[(A, s)]["h"]["test_curve_per_image"][-1])[ix].sum(0))
                return None if fr is None else float(fa - fr)
            pt = [e1(s, slice(None)) for s in ss]
            if any(x is None for x in pt):
                C["E1"][A] = dict(word="not comparable (A's traced length outside random's range)", per_seed=pt)
            else:
                C["E1"][A] = word(pt, [np.mean([e1(s, ix) for s in ss]) for ix in idx])
            last = lambda arm, s: next(r for r in C["per_arm"][arm] if r["seed"] == s)["length"][-1]
            C["E2"][A] = {s: round(last(A, s) / max(1, last("random", s)), 4) for s in ss}
        out["cost"][ds] = C
        print(f"== {ds}: arms {arms}, seeds {seeds}, excluded {[e for e in out['excluded'] if ds in e]}")
        for arm, v in P.items():
            print(f"   per-image {arm:9s} median {v['median']:.3f} below0.1 {v['share_below_0_1']:.3f}"
                  + (f" vs random: higher {v['vs_random']['share_higher']:.2f} lower {v['vs_random']['share_lower']:.2f}"
                     if "vs_random" in v else ""))
        for k, v in out["thin"].get(ds, {}).get("contrasts", {}).items():
            print(f"   {k}: {v['word']} (mean {v['mean']:+.4f}, CI {v['ci'][0]:+.4f}..{v['ci'][1]:+.4f})")
        for k, v in C["E1"].items():
            print(f"   E1 {k} - random at equal traced length: {v['word']}" +
                  (f" (mean {v['mean']:+.4f})" if "mean" in v else "") + f" | E2 length ratio {C['E2'].get(k)}")
    json.dump(out, open(f"{a.out}/b6_read.json", "w"), indent=1)
    charts(out, a.out)
    print("checks:", "all ok" if not out["excluded"] else f"excluded {out['excluded']}")


def charts(out, d):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#f4f4f4", "axes.facecolor": "#f4f4f4", "font.size": 9})
    dss = sorted(out["perimage"])
    fig, ax = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 3.4), squeeze=False)
    for a_, ds in zip(ax[0], dss):
        P = out["perimage"][ds]; arms = sorted(P)
        a_.bar(arms, [P[x]["median"] for x in arms], color="#3b6fb6")
        a_.errorbar(arms, [P[x]["median"] for x in arms],
                    yerr=[[P[x]["median"] - P[x]["iqr"][0] for x in arms], [P[x]["iqr"][1] - P[x]["median"] for x in arms]],
                    fmt="none", ecolor="#222", capsize=3)
        a_.set_title(f"{ds}: per-image F1 (median, IQR)"); a_.tick_params(axis="x", rotation=45)
    fig.tight_layout(); fig.savefig(f"{d}/b6_perimage.png", dpi=150); plt.close(fig)
    if out["thin"]:
        dss = sorted(out["thin"])
        fig, ax = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 3.4), squeeze=False)
        for a_, ds in zip(ax[0], dss):
            R = out["thin"][ds]["recall"]; arms = sorted(R); x = np.arange(len(arms))
            for k, (b, col) in enumerate(zip(L.BINS, ("#c0392b", "#e69f00", "#3b6fb6"))):
                a_.bar(x + (k - 1) * 0.27, [R[m][b] for m in arms], 0.27, label=b, color=col)
            a_.set_xticks(x); a_.set_xticklabels(arms, rotation=45); a_.set_ylim(0, 1)
            a_.set_title(f"{ds}: skeleton recall by crack width"); a_.legend(fontsize=7, loc="lower right", framealpha=0.9)
        fig.tight_layout(); fig.savefig(f"{d}/b6_thin.png", dpi=150); plt.close(fig)
    dss = sorted(out["cost"])
    fig, ax = plt.subplots(1, len(dss), figsize=(4.2 * len(dss), 3.4), squeeze=False)
    for a_, ds in zip(ax[0], dss):
        for arm, rows in sorted(out["cost"][ds]["per_arm"].items()):
            Lm = np.mean([r["length"] for r in rows], 0); Im = np.mean([r["images"] for r in rows], 0)
            a_.plot(Im, Lm, marker="o", ms=3, label=arm)
        a_.set_xlabel("labelled pool images"); a_.set_ylabel("traced length (px at 256)")
        a_.set_title(f"{ds}: annotation-cost proxy"); a_.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{d}/b6_cost.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
