# Pre-registration DRAFT: CACAIE revision, Group B (written 9 Dec 2026, ~20:20)

**Status: DRAFT, not pre-registered.** It becomes the pre-registration only when Kamil approves it and it is
committed under a new name without "DRAFT", before any Group B job is submitted. Compute needs Kamil's approval stage by
stage (section 7).

**What had been seen when this was written:**
- Group A (seed 42, all 7 arms × 3 datasets, without the BatchNorm fix), read descriptively (`2026-12-09_groupA_read.md`);
- the noise check (Hamilton8 vs NCC within run-to-run noise, `2026-12-09_noise_check.md`);
- the drops diagnosis (BatchNorm statistics cause the drops; repeat spread 0.139 → 0.040 with the fix, `2026-12-09_drops_diagnosis.md`);
- the dyn_rl budget check (budget stays at the even split, scale 1.01–1.04, `2026-12-09_dynrl_budget_check.md`).
- Not yet seen: the addendum B smoke runs (19702577, 19702578, pending).

Everything in the Group A pre-registration (`2026-12-09_preregistration_groupA.md`) holds unless changed here or in
addenda A (CrackSeg9k photo split) and B (BatchNorm recompute).

## 1. What changes from Group A

| change | why |
|---|---|
| `bn_recompute: true` for every arm and run (addendum B) | removes the one-cycle drops; makes 3 seeds enough to read |
| seed 42 is rerun with the fix; Group A's seed 42 is **not** used for any claim | protocol changed after Group A |
| `save_cycle_ckpts: true` | B6 (per-image and thin-crack analysis) and any later check without rerunning |
| per-image test counts saved for the final model (TP, FP, FN pixels per test image) | the bootstrap in the reading rule needs them; **code to add before launch** |
| dyn_rl kept as in the paper; its per-cycle budget is reported (Kamil, 9 Dec) | the budget head does not learn in 8 updates |
| all arms of one dataset × seed run on one cluster | every comparison is within a seed, so it stays within one cluster |

Datasets and splits as run in Group A: DeepCrack (pool 250, R 50, test 237), CrackSeg9k photo-grouped split (pool 7,224,
R 103, test 1,832; addendum A), OmniCrack30k dedup (pool 13,963, R 100, test 2,080). Professor Jelena's approval of
OmniCrack30k as the third dataset is still to be asked.

## 2. B1 · three seeds, all arms (answers R1.4, R1 minor 2 and 4)

- Seeds 42, 123, 2026. Arms dyn_rl, fixed_rl, entropy, random, rand_filt, full; **sched: Kamil to decide** (see Q1).
- 3 datasets × 3 seeds × 6 arms = 54 runs (63 with sched).
- The initial set and R do not change with the seed (as in Group A and the paper). The seed changes weight init, shuffles
  and picks.

## 3. B2 · size of the reward set R (answers R2.4, R1.1)

- fixed_rl and dyn_rl with R = 25, 50, 100, 200 on CrackSeg9k and OmniCrack30k; DeepCrack 25 and 50 only (200 does not
  fit). The default size is already in B1.
- 3 seeds → 42 new runs. R is drawn with seed 12345 as a nested series (the 25 are inside the 50, and so on) so sizes
  differ only in the extra images. **Code check before launch:** the current draw is nested or must be made so.
- Labels reported include R, so a bigger R costs more labels.

## 4. B3 · core-set (answers R1.5)

- New arm `coreset`: k-centre greedy on the current model's bottleneck features (mean-pooled), whole pool, fixed budget.
- CrackSeg9k, 3 seeds → 3 runs (Q3: all three datasets would add 6 runs, about 6 Turing-h).
- **Code to write and smoke-test before launch.**

## 5. B4 · oracle epochs (answers R1 minor 8)

- fixed_rl and dyn_rl with oracle_epochs 2 and 15 (5 is in B1), CrackSeg9k, 3 seeds → 12 runs.

## 6. B5, B6

- **B5 controlled redundancy (R1.7, R2.2): design not written.** It gets its own addendum before any run.
- **B6 per-image F1, thin cracks, annotation-cost proxy (R1.7, R2.3):** inference on the saved checkpoints of B1. Scripts
  and metric definitions go in their own addendum before they read any checkpoint.

## 7. Compute and order (needs Kamil's approval per stage)

Per-run Turing-hours as in `~/GPU_estimate_2026-12.md` (DeepCrack AL 0.15 / full 0.25; CrackSeg9k 1.02 / 2.37;
OmniCrack30k 1.72 / 4.47). The BatchNorm recompute adds one forward pass over the labelled set per cycle (small).
H200 ≈ Turing ÷ 3.5.

| stage | runs | Turing-h | ≈ H200-h |
|---|---|---|---|
| B1 without sched | 54 | 65 | 19 |
| B1 sched (if kept) | +9 | +9 | +3 |
| B2 | 42 | 50 | 14 |
| B3 (CrackSeg9k) | 3 | 4 | 1 |
| B4 | 12 | 13 | 4 |
| **total without B5** | 111 (120) | ≈ 132 (141) | ≈ 38 (40) |

Order: B1 first (it carries the main claims), then B3 and B4 (small), then B2. NCC has no GPU before 17 Dec (forecast
9 Dec), so Hamilton8 (2 H200 at a time) carries most of it: B1 alone is about 10 h of wall time if both GPUs run.

## 8. Reading rule

**Validity checks first** (`check_runs.py`, extended): V1–V5 as in Group A, plus
- V6: `bn_recompute` is on and `bn_recompute_time` is logged for every cycle;
- V7: per-image test counts exist for the final model and sum to the logged test F1;
- V8: all arms of a dataset × seed ran on the same cluster.

A run that fails is reported and rerun, not read.

**Primary measure:** crack-pixel F1 on test of the final model (end of cycle 8), labels including R.

**Contrasts, per dataset** (difference A − B in final test F1):

| # | A − B | question |
|---|---|---|
| P1 | fixed_rl − rand_filt | does the learned pick beat a uniform pick within the same filter, same budget? |
| P2 | rand_filt − random | does the entropy filter help? |
| P3 | dyn_rl − fixed_rl | does the dynamic-budget arm differ? (expected ≈ 0: its budget stays even) |
| P4 | fixed_rl − entropy, fixed_rl − random, dyn_rl − entropy, dyn_rl − random | the paper's main comparisons |
| B3 | coreset − random, fixed_rl − coreset | R1.5 |
| B2 | (R = 25) − (R = 100) and (R = 200) − (R = 100), for fixed_rl and dyn_rl | does the RL need a large R? |
| B4 | (2 epochs) − (5), (15) − (5), for fixed_rl and dyn_rl | sensitivity to oracle epochs |

**Words** (as in the Group A pre-registration):
- **"higher"** if the difference is positive for all 3 seeds **and** the 95 % bootstrap interval is above 0 (1,000
  resamples of test images; in each resample, F1 from pooled per-image counts, averaged over seeds);
- **"lower"** if both hold the other way;
- otherwise **"no clear difference"**.

No correction for multiple contrasts; the paper reports every contrast in this table, whatever its word.

**Secondary (descriptive):** mean test F1 over cycles 1–8; mIoU; gap to `full`; dyn_rl's per-cycle budgets; the
learning curves with seed bands.

## 9. Open questions for Kamil before this becomes the pre-registration

- **Q1:** keep `sched` in B1? With dyn_rl's even budget it repeats rand_filt; dropping it saves 9 runs. The note says keep
  only if Professor Jelena wants it.
- **Q2:** 3 seeds, or 5 (adds 36 B1 runs, about 43 Turing-h)? With the fix, the repeat spread is 0.04, so 3 may be enough.
- **Q3:** core-set on CrackSeg9k only, or on all three datasets?
- **Q4:** approve B1 compute (≈ 19 H200-h) after the smoke passes?

## 10. Code still to do before launch

1. Per-image test counts for the final model (V7).
2. Nested R draw for B2 (check, maybe change).
3. `coreset` strategy + smoke.
4. `make_configs.py` for Group B (`bn_recompute`, `save_cycle_ckpts`, seeds, B2/B4 variants) → `config/revision_B/`.
5. `check_runs.py` V6–V8.
