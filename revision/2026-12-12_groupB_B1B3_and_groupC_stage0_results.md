# Group B (B1 + B3) and Group C stage 0: results

Written Sat 12 Dec 2026, 18:15, after all B1/B3 jobs on Hamilton8 finished (last 12 Dec 03:50).
Reading rule: Group B pre-registration (`2026-12-10_preregistration_groupB.md`, section 8) and Group C pre-registration
(`2026-12-11_preregistration_groupC.md`, stage 0). Reader `scripts/revision/groupB_read.py` (written today after the validity check,
which prints each run's final F1, and before any contrast was computed; it follows section 8 as written) → `results/revision_B_read/`; stage 0 `groupc_read.py stage0` → `results/revision_C/S0_read/stage0.json`.

## Validity

- Fetched add-only (`fetch_ham_B.sh`). `check_runs.py --group B`: **ALL CHECKS PASS** on B1 (61 runs) and B3 (9 runs).
- **Missing:** OmniCrack30k seed 42 `dyn_rl` and `rand_filt` (failed V1 on 10 Dec, moved to `_failed_V1_20261210/`,
  not read). Rerun Hamilton8 19709440 still pending (end of queue). Every OmniCrack30k contrast with dyn_rl or rand_filt
  has 2 seeds and gets no word ("pending"). OmniCrack30k `sched` s42 replays the failed dyn_rl's budgets (addendum E:
  rerun sched too if the new budgets differ); its contrast P5 is pending anyway.

## B1 + B3: final test F1 (mean of 3 seeds)

| arm | DeepCrack | CrackSeg9k (photo split) | OmniCrack30k |
|---|---|---|---|
| dyn_rl | 0.767 | 0.564 | 0.450 (2 seeds) |
| sched | 0.764 | 0.609 | 0.435 |
| fixed_rl | 0.755 | 0.560 | 0.448 |
| entropy | 0.760 | 0.581 | 0.460 |
| random | 0.757 | 0.551 | 0.391 |
| rand_filt | 0.761 | 0.546 | 0.484 (2 seeds) |
| coreset | 0.709 | 0.515 | 0.441 |
| all labels | 0.790 | 0.534 | 0.453 |

## Contrasts (pre-registered words)

| # | A − B | DeepCrack | CrackSeg9k | OmniCrack30k |
|---|---|---|---|---|
| P1 | fixed_rl − rand_filt | −0.006 no clear difference | **+0.014 higher** | pending |
| P2 | rand_filt − random | +0.004 no clear difference | −0.005 no clear difference | pending (+0.073) |
| P3 | dyn_rl − fixed_rl | +0.012 no clear difference | +0.004 no clear difference | pending (−0.029) |
| P5 | sched − rand_filt | +0.003 no clear difference | **+0.063 higher** | pending |
| P4a | fixed_rl − entropy | −0.005 no clear difference | −0.022 no clear difference | −0.013 no clear difference |
| P4b | fixed_rl − random | −0.003 no clear difference | +0.009 no clear difference | **+0.057 higher** |
| P4c | dyn_rl − entropy | +0.008 no clear difference | −0.017 no clear difference | pending |
| P4d | dyn_rl − random | +0.010 no clear difference | +0.013 no clear difference | pending (+0.040) |
| B3a | coreset − random | **−0.049 lower** | −0.036 no clear difference | **+0.051 higher** |
| B3b | fixed_rl − coreset | +0.046 no clear difference | +0.045 no clear difference | +0.006 no clear difference |

Intervals, per-seed differences: `results/revision_B_read/groupB_read.json`; charts `groupB_curves.png`, `groupB_contrasts.png`.

## What it says (plain)

- **The RL picks do not beat the simple baselines in a way that holds across datasets.** Of the paper's main comparisons
  (P4), one is "higher" (fixed_rl over random on OmniCrack30k); the rest are "no clear difference".
- **P1 (RL vs a uniform pick within the same filter) is higher on CrackSeg9k only, by 0.014**; no clear difference on DeepCrack.
- **P5 (sched − rand_filt) higher on CrackSeg9k (+0.063)**, although sched only replays dyn_rl's near-even budgets
  (e.g. 280–282 vs 281 per cycle). The policy is the same as rand_filt; only the random draws differ. So this "higher"
  shows how much the final model moves with the draw, not a real effect (see caveat).
- **Core-set:** lower than random on DeepCrack, higher on OmniCrack30k, no clear difference on CrackSeg9k.
- **dyn_rl's budget stays even** (as found 9 Dec), so dyn_rl ≈ fixed_rl (P3 no clear difference where read).
- **All labels** is the best arm on DeepCrack (0.790) but below most AL arms on CrackSeg9k and OmniCrack30k, as in
  Group A (it uses the paper's epoch schedule, ~4× the AL steps; still unexplained).

## Caveat (important for the claims)

- The pre-registered interval resamples **test images only**. It does not include training noise between seeds. The
  per-seed differences spread by ±0.03 to ±0.1 (ticks in the contrast chart), so a "higher" with three small positive
  seeds (P1 CrackSeg9k, P5 CrackSeg9k) is fragile. P5 is the clearest sign: two arms with the same policy differ by 0.063.
- The final model is a single cycle; curves still zig-zag by up to 0.1 between cycles (e.g. DeepCrack fixed_rl cycle 7,
  coreset cycle 8) even with the BatchNorm fix. The mean over cycles 1–8 (secondary) is steadier.

## Group C stage 0: room for a learned stop

U = test F1 − 0.1 · k/8. S0 = U(stop at the cycle chosen on R) − U(end), per dataset, curves of rand_filt and fixed_rl.

| curves | DeepCrack | CrackSeg9k | OmniCrack30k |
|---|---|---|---|
| fixed_rl | **+0.067 higher** (stop at cycle 1–2) | **+0.048 higher** (cycle 4–5) | +0.054 no clear difference (s42 never stops: 0.000) |
| rand_filt | **+0.061 higher** | **+0.058 higher** | descriptive (2 seeds) +0.005 |

- **Gate (pre-registration): room for π_B exists** (S0 "higher" on DeepCrack and CrackSeg9k). Stage 1 had no schedule room.
- Most of the gain is the label cost saved by stopping early (up to 0.1 at λ = 0.1). On DeepCrack test F1 itself
  falls a little when stopping at cycle 1–2 on one seed (s42: 0.80 → 0.74); on CrackSeg9k the stopped model often has
  a higher test F1 than the end model, because the end model dips.
- So the stop part of π_B has something to find; the budget-schedule part does not (stage 1).
