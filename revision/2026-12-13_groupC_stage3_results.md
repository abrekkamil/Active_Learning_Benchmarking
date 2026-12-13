# Group C stage 3: frozen policies in full-size runs, results

Written Sun 13 Dec 2026, after all 9 NCC jobs finished (1223781–89, last 08:52). Rule: Group C pre-registration
section 3 (C1–C4) and addendum B (C5, C6). Reader `scripts/revision/groupc_s3_read.py` (written today after the
validity check, which prints each run's labels; before any contrast was computed) → `results/revision_C/S3_read/`
(`stage3.json`, `stage3.png`). E+F = stage 1's even arm (same NCC GPU types).

## Validity

- `check_runs.py results/revision_C/S3 --prefix rvC3_ --group B`: V1 same initial set in every arm (all 9 dataset × seed);
  V5 R sizes ok; V6/V7 ok; V8 all on NCC. V9: per-cycle budgets add up to the labels used in all 36 runs.
- V2 (same number of updates) and V3 (9 test points) "fail" only for runs whose learned budget stopped early or hit the
  label cap: they train fewer cycles by design. These Group B checks do not apply to stop arms (pre-registration:
  "where they apply"). The reported model of every run equals its last test point (checked in the reader).

## What the policies did

| dataset | B+F / B+S (same budget actions per seed) | Bg+F (greedy) |
|---|---|---|
| DeepCrack | s42 full budget; s123 3 labels then stop; s2026 stop at once (0 labels) | 0.5× every cycle (half the labels) |
| CrackSeg9k | mixed 0.5×–2×; hit the cap early on s42; s123 used 94 % | 1× every cycle (= even) |
| OmniCrack30k | mixed; s123 used 69 %; s42, s2026 full budget | 0.5× every cycle |

## Contrasts (U, λ = 0.1)

| # | A − B | DeepCrack | CrackSeg9k | OmniCrack30k |
|---|---|---|---|---|
| C1 | B+F − E+F | +0.023 no clear difference | **−0.065 lower** | −0.051 no clear difference |
| C2 | E+S − E+F | **−0.027 lower** | **−0.033 lower** | −0.024 no clear difference |
| C3 | B+S − E+F | −0.019 no clear difference | −0.024 no clear difference | −0.019 no clear difference |
| C4 | B+S − B+F | **−0.042 lower** | **+0.041 higher** | +0.032 no clear difference |
| C5 | Bg+F − B+F | +0.007 no clear difference | +0.048 no clear difference | −0.013 no clear difference |
| C6 | Bg+F − E+F | +0.030 no clear difference | −0.016 no clear difference | **−0.065 lower** |

λ = 0.05 and 0.2 (secondary): the words stay the same except DeepCrack C1 and C6 become "higher" at λ = 0.2 (labels
dear), DeepCrack C3 "lower" at λ = 0.05, OmniCrack30k C6 "no clear difference" at λ = 0.2.

## What it says (plain)

- **Neither learned policy beats the simple baseline (even budget, random pick in the filter) on any dataset.**
  The full method (C3) shows no clear difference on all three.
- **The learned budget/stop (C1)** is lower on CrackSeg9k, no clear difference elsewhere. On DeepCrack it stopped
  almost at once on 2 of 3 seeds; that pays only when labels are dear (λ = 0.2).
- **The learned image choice (C2)** is lower than random on DeepCrack and CrackSeg9k. The simulator (64 px) result
  (a tie) did not carry over.
- **Greedy vs sampled (C5)**: no clear difference on any dataset. Greedy = half the labels on DeepCrack/OmniCrack30k;
  that costs F1 on OmniCrack30k (C6 lower).
- Stage 0 showed room for a stop rule; the learned stop did not use it reliably (its stop points vary by seed from
  "never" to "at once").

## Caveats

- Same as Group B: the interval covers test images, not training noise. Seeds disagree in most contrasts.
- Policies were trained in a 64 px simulator with 20 updates and had not converged (stage 2).
