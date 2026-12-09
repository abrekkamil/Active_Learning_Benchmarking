# Why dyn_rl split its budget evenly (Group A) · 9 Dec 2026

Descriptive check, no new GPU run. Written after the Group A read (7c0b580).
Inputs: the three Group A dyn_rl result files, `src/rl_active_learning.py`, `src/models.py`.
Script: `scripts/revision/dynrl_budget_sim.py` (CPU, toy) → `results/revision_dynrl/budget_sim.json`.

## What was seen

Per-cycle budgets (cycles 1–8):

| dataset | base per cycle | budgets | scale used (back-solved) |
|---|---|---|---|
| DeepCrack | 6 | 6 6 6 6 6 6 6 6 | 1.00–1.17 every cycle (integer rounding hides more) |
| CrackSeg9k (photo split) | 144 | 147 147 148 148 148 148 148 118 | 1.021–1.035 |
| OmniCrack30k | 279 | 283 283 283 283 283 283 283 251 | 1.014–1.018 |

The scale may go from 0.5 to 1.5. In every run it stayed within about 0.04 of 1.0.
The smaller last cycle is not a choice: `match_static_budget` fixes the total, so the
last cycle gets what is left.

## Why (from the code)

1. **It starts at 1.0.** scale = 0.5 + sigmoid(z). A fresh policy gives z near 0, so sigmoid(z) ≈ 0.5 and the scale ≈ 1.0, the even split.
2. **It can hardly move.** One policy update per cycle: 8 updates in a run, Adam at lr 1e-4. Each weight moves about 1e-4 per update, so z moves by a few hundredths (toy check below).
3. **The entropy bonus pulls it back to 1.0.** The term −β·H(sigmoid(z)) is largest at sigmoid(z) = 0.5, the even split.
4. **The budget is not sampled.** The budget is a fixed function of z, yet log sigmoid(z) is added to the log-probability as if it were a sampled action. The update therefore raises z after any reward above the baseline and lowers it after any reward below, whatever budget was used. This is not a valid policy-gradient signal for the budget.
5. **The cost term is tiny.** The cost penalty is 0.002–0.004 per cycle. The reward (change in R F1, clipped to ±0.1) swings by ±0.1, and part of that swing is the BatchNorm drops (see `2026-12-09_drops_diagnosis.md`). Nothing tells the policy to save labels.
6. **The total is fixed.** With `match_static_budget`, dyn_rl can only move labels between cycles, never spend fewer. This cap predates the revision (commit 5709729, 3 Aug 2026; also used in the `nocost` and `headfree` configs).

So the "dynamic budget" was, in practice, the static budget plus 1–3 % per cycle.
`sched` replays these budgets, so in Group A `sched` = an even schedule = `fixed_rl`'s budget.

## Toy check

A fresh `PolicyNet` with the same update rule (Adam lr 1e-4, clip 1.0, β 0.01, baseline
momentum 0.9), fed with each run's logged rewards and budgets. The states are synthetic
(two input scales), so this shows how far the scale *can* move; it does not replay the run.
20 random starts per case, CPU on one thread.

| case | start scale (5th / 50th / 95th percentile) | movement over the 8 updates (median / 95th pct / max) |
|---|---|---|
| inputs small (0.1) | 0.989 / 0.998 / 1.013 | 0.002 / 0.004 / 0.005 |
| inputs large (1.0) | 0.97 / 1.005 / 1.035 | 0.010–0.020 / 0.023–0.026 / 0.024–0.032 |

(Ranges are over the three datasets; the numbers barely differ between them.)
To reach a scale of 0.6 or 1.4, z must move by about 2.2; the update moves it by a few
hundredths per run. This matches what the logs show (scale 1.01–1.04).

## What this means for the paper and Group B (proposals, nothing changed)

- Group A stays as run. Describe dyn_rl honestly: in this protocol its budget head did not learn; its result is the image policy with an even budget.
- Options for Group B (needs Kamil's choice and an addendum before any run):
  - (a) keep dyn_rl as in the paper and report that the budget stays even (simplest, honest);
  - (b) make the budget a sampled action (e.g. a categorical over a few scales, or a Beta), with a proper log-probability, and no entropy pull to 1.0;
  - (c) drop the dynamic-budget claim and the `sched` arm.
- With 8 cycles per run, any learned budget gets only 8 rewards. Learning the budget across runs (or across datasets) would be a new method, not a fix.

## Decision (Kamil, 9 Dec 2026, ~19:30)

**Option (a): keep dyn_rl as in the paper and report it.** No code change to the budget head.
Written after Group A and this check had been read; nothing of Group B has run.

For the Group B pre-registration:
- dyn_rl runs unchanged; record per cycle the budget, the scale (back-solvable from the budget) and the reward, as now.
- `sched` stays as defined (replays dyn_rl's budgets); expect it to be an even schedule. Keep it only if Professor Jelena wants the arm; otherwise it can be dropped in the pre-registration with this note as the reason.
- Paper wording (draft): "In our protocol the budget head stayed near its initial even split (scale 1.01–1.04 of the static budget on all datasets), so dyn_rl's results reflect its learned image selection with an effectively static budget."

## Correction (9 Dec 2026, ~21:00)

The runs import `PolicyNet` from the package `src/models/rl_models.py`, not from `src/models.py`
(the package shadows the file). The two classes are identical line for line, so the toy check stands.
