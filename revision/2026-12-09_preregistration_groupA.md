# Pre-registration: CACAIE revision, Group A (written 9 Dec 2026, before any revision run)

**Status: PRE-REGISTERED.** Kamil approved it and the Group A submission on 9 Dec 2026 (about 11:30). It was committed
before any Group A job was submitted. Only the smoke test (job 1218472: DeepCrack, 2 cycles × 5 steps, mechanics only)
has run with this protocol, and its F1 values were not read as results.

**What had been seen when this was written:** the August "matched" and "leakage" runs (old protocol), the paper's
published numbers, and the 7 Dec GPU probes (timings only). No run with this protocol has been read.

## 1. Why (reviewer comments)

| change | answers |
|---|---|
| a separate reward/selection set R, charged to the budget; test untouched | R1.1, R2.4 |
| the same number of optimiser steps for every arm; the same initial set | R1.4 |
| controls that separate the learned policy, the entropy filter and the dynamic budget | R1.3 |
| a third dataset: deduplicated OmniCrack30k (Professor Jelena to approve) | R2.3, R1.2 |
| learning curves on test, full supervision as a reference | R1 minor 2, R1 minor 9 |

## 2. Data and split

| dataset | pool (train minus R) | R | test | initial | added per cycle | cycles |
|---|---|---|---|---|---|---|
| DeepCrack | 250 | 50 | 237 (official test) | 45 | 6 | 8 |
| CrackSeg9k | 7,232 | 100 | 1,827 (official test) | 361 (5 %) | 144 (2 %) | 8 |
| OmniCrack30k, dedup | 13,963 | 100 | 2,080 (manifest test) | 698 (5 %) | 279 (2 %) | 8 |

- R is drawn once from train/ with seed 12345 and is the same for every arm and seed.
- OmniCrack30k is the agentic-AL project's manifest `omnicrack30k_9kformat.csv`. It drops 8 subsets that are the same
  datasets as CrackSeg9k sources, plus matched photos (note `agentic_al/notes/2026-10-13_omnicrack30k_import.md`). Its own
  validation and "card" rows are not used. Images are resized to 256 × 256, like the other datasets.
- **Labels reported = pool labels + R** (R needs labels too).

## 3. Protocol (every arm)

- U-Net (UNetExact), Adam 1e-3, batch 8, 256 px, cross-entropy, argmax (no threshold).
- **Fixed steps:**
  - Warm-up: 3 epochs of the initial set (DeepCrack 18 steps, CrackSeg9k 138, OmniCrack30k 264).
  - Each cycle: 10 epochs at the mean labelled size over cycles 1–8 (90, 1,270 and 2,450 steps). This is the old epoch
    schedule's average.
  - Identical for every arm. The RL arms also train their oracle (5 epochs on the initial set), logged separately.
- **Initial set:** simple_diversity (k-means on image statistics, fixed seed). It is the same for every arm and every seed.
- **Reported model:** the model at the end of each cycle. Nothing is chosen on R or on test (`ckpt_rule: last`).
- **R:** scored once per cycle. The RL reward reads it (change in crack F1, clipped to ±0.1, as in the paper). No other arm
  uses it.
- **Test:** scored once per cycle for the learning curve. Nothing in the run reads it.

## 4. Arms

| arm | picks images | budget per cycle |
|---|---|---|
| dyn_rl | learned policy, within the entropy filter (top 40 % by oracle entropy) | learned (0.5–1.5 × base), total capped at the fixed arms' total |
| fixed_rl | learned policy, within the entropy filter | fixed |
| entropy | top mean pixel entropy, whole pool | fixed |
| random | uniform, whole pool | fixed |
| rand_filt | uniform, within the entropy filter | fixed |
| sched | uniform, within the entropy filter | dyn_rl's per-cycle budgets (same dataset, same seed) |
| full | every pool image, no AL (reference) | – (DeepCrack 100 epochs, CrackSeg9k and OmniCrack30k 50 epochs of the pool, as in the paper) |

Decomposition (R1.3):
- rand_filt vs random → the entropy filter;
- sched vs rand_filt → the dynamic budget;
- dyn_rl vs sched → the learned image pick.

## 5. Runs

- Group A: seed 42, the 7 arms × 3 datasets = 21 runs.
- Estimated about 27 Turing-GPU-hours (≈ 14 A100-hours). Without per-epoch validation, AL runs are cheaper than in the
  report.
- Group B1 adds seeds 123 and 2026 (separate approval).

## 6. Reading rule

- **Primary:** crack-pixel F1 on test of the final model (end of cycle 8), against labels incl. R.
- **Secondary:**
  - the mean test F1 over cycles 1–8 (area under the learning curve);
  - mIoU;
  - the gap to full supervision.
- **Group A (one seed) is descriptive only:** tables and curves, no "better" or "worse".
- **Claims wait for Group B1 (3 seeds).** For each pair in section 4 and dyn_rl / fixed_rl vs entropy / random, take the
  difference in final test F1:
  - **"higher"** if it is positive for all 3 seeds **and** the 95 % bootstrap interval (1,000 resamples of test images,
    averaged over seeds) is above 0;
  - **"lower"** if both hold the other way;
  - otherwise **"no clear difference"**.
- Validity checks, before any reading (`scripts/revision/check_runs.py`):
  - V1: the same initial set in every AL arm;
  - V2: the same main-model update count;
  - V3: a test-curve point every cycle, and the final model is "last";
  - V4: sched's budgets equal dyn_rl's;
  - V5: the same R.
  - A run that fails a check is reported and rerun, not read.

## 7. Known limits

- One seed in Group A.
- Runs may land on different GPU types (A100, Turing, MIG): small numeric differences, no bias between arms. The GPU type is
  logged per run.
- The initial set does not vary by seed (as in the paper).

## 8. Code

- Branch `revision-cacaie-dec2026` of the paper repo. Every new switch defaults to the old behaviour.
- Files:
  - `config/config.py` (new fields);
  - `src/revision_protocol.py` (fixed steps, test curve);
  - `src/active_learning.py` and `src/rl_active_learning.py` (seeding, fixed steps, random, rl_selector, budget_schedule,
    ckpt_rule);
  - `src/data_modules/{deepcrack,CrackSeg9K,factory,omnicrack30k}.py` (R as a count; the new loader).
- Configs: `scripts/revision/make_configs.py` → `config/revision/`. sched: `make_sched_config.py`.
- Jobs: `scripts/revision/run_arms.sbatch`.
