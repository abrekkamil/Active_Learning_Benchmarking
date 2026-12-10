# Pre-registration: CACAIE revision, Group B (drafted 9 Dec 2026 ~20:20; pre-registered 10 Dec 2026 ~16:20)

**Status: PRE-REGISTERED.** Kamil approved it on 10 Dec ~16:15 ("Yes, submit B1+B3"). It is committed before any
Group B job is submitted. The text is the draft's (`2026-12-09_preregistration_groupB_DRAFT.md`, last 95de046 +
2aedd31) with only this header, the "seen" list, Q4 and section 10's last line updated. Compute is approved stage by
stage: **B1 + B3 approved** (9 jobs, ≈ 24 H200-h); **B2 and B4 approved 10 Dec ~16:45** ("Approve B2 and B4 too"; 12 jobs,
≈ 23 H200-h; nothing of Group B had run or been read then); B5 and B6 their own addenda.

**What had been seen when this was written:**
- Group A (seed 42, all 7 arms × 3 datasets, without the BatchNorm fix), read descriptively (`2026-12-09_groupA_read.md`);
- the noise check (Hamilton8 vs NCC within run-to-run noise, `2026-12-09_noise_check.md`);
- the drops diagnosis (BatchNorm statistics cause the drops; repeat spread 0.139 → 0.040 with the fix, `2026-12-09_drops_diagnosis.md`);
- the dyn_rl budget check (budget stays at the even split, scale 1.01–1.04, `2026-12-09_dynrl_budget_check.md`).
- the addendum B smoke runs (19702577 random, 19702578 fixed_rl, 19702626 coreset; DeepCrack seed 42, read in
  `2026-12-10_bnsmoke_read.md`, ab1bbba): criteria 1–3 pass; criterion 4 fails by 0.002 (largest per-cycle gap 0.042,
  limit 0.04), diagnosed as GPU noise; checks V1–V8 pass. Kamil accepted the smoke on 10 Dec ~16:15. Seed 42 of
  DeepCrack is part of B1, so these three smoke curves had been seen; the B1 runs are new runs, and the smoke runs are
  not read as B1 results.
- Nothing else of Group B had been seen.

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

- Seeds 42, 123, 2026. Arms dyn_rl, sched, fixed_rl, entropy, random, rand_filt, full (sched kept: Q1, Kamil 9 Dec).
- 3 datasets × 3 seeds × 7 arms = 63 runs.
- The initial set and R do not change with the seed (as in Group A and the paper). The seed changes weight init, shuffles
  and picks.

## 3. B2 · size of the reward set R (answers R2.4, R1.1)

- fixed_rl and dyn_rl with R = 25, 50, 100, 200 on CrackSeg9k and OmniCrack30k; DeepCrack 25 and 50 only (200 does not
  fit).
- **Fixed pool across R sizes (changed 9 Dec ~21:30, before any run; Kamil approved ~22:00).** If a smaller R
  left more images in the pool, the pool and the initial set (k-means on the pool) would change with R, and the sweep
  would mix two effects. So in every B2 run the largest R block (200 images; DeepCrack 50) is kept out of the pool, and
  R = k is the first k images of that block. Images of the block not in R are unused. Pools: CrackSeg9k 7,126,
  OmniCrack30k 13,863, DeepCrack 250 (= B1).
- So the sizes are nested (the 25 are inside the 50, and so on) and differ only in R. Built and checked
  (`scripts/revision/tests/test_rsizes.py`): DeepCrack and OmniCrack30k by the loaders' seeded shuffle with `val_reserve`;
  CrackSeg9k by folders `~/Datasets/crackseg9k_photosplit_20261209_R{25,50,100,200}` (`make_cs_rsizes.py`: same group
  order as addendum A, exact sizes; R and pool never share a photo group).
- Because the pool differs from B1's, R = 100 is run inside B2 on CrackSeg9k and OmniCrack30k (12 more runs than
  first planned). DeepCrack's largest R is its default, so its R = 50 runs are B1's.
- 3 seeds → 54 runs. The step counts follow the pool as in Group A (CrackSeg9k 135 + 1,250 per cycle; OmniCrack30k 261 +
  2,430), the same for every R size.
- Labels reported include R, so a bigger R costs more labels.

## 4. B3 · core-set (answers R1.5)

- New arm `coreset`: k-centre greedy on the current model's bottleneck features (mean-pooled), whole pool, fixed budget.
- All three datasets, 3 seeds → 9 runs (Q3, Kamil 9 Dec).
- Code written (`kcenter_greedy`, `embed` in `src/revision_protocol.py`; CPU test matches a brute-force k-centre greedy).
  Distances are Euclidean on the raw pooled features. GPU smoke: Hamilton8 job 19702626 (DeepCrack, seed 42).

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
| B1 (7 arms) | 63 | 74 | 21 |
| B2 | 54 | 67 | 19 |
| B3 (3 datasets) | 9 | 9 | 3 |
| B4 | 12 | 13 | 4 |
| **total without B5** | 138 | ≈ 163 | ≈ 47 |

Order: B1 first (it carries the main claims), then B3 and B4 (small), then B2. NCC has no GPU before 17 Dec (forecast
9 Dec), so Hamilton8 (2 H200 at a time) carries most of it: B1 alone is about 11 h of wall time if both GPUs run.

Disk: B1 and B3 save a checkpoint per cycle (B6). At about 67 MB per checkpoint and 9 per run, that is about 43 GB for
72 runs. This fits on Hamilton8's /nobackup (600 GB), not in the NCC home (about 50 GB free): B1/B3 runs that go to NCC
must keep `save_cycle_ckpts` off, or move their checkpoints out as they finish.

## 8. Reading rule

**Validity checks first** (`check_runs.py`, extended): V1–V5 as in Group A, plus
- V6: `bn_recompute` is on and `bn_recompute_time` is logged for every cycle;
- V7: per-image test counts exist for the final model and sum to the logged test F1;
- V8: all arms of a dataset × seed ran on the same cluster (read from each run's `results_dir`; runs also log host and GPU).
- B2 only: V5 allows different R sizes but each must equal the size in the run's name.

A run that fails is reported and rerun, not read.

**Primary measure:** crack-pixel F1 on test of the final model (end of cycle 8), labels including R.

**Contrasts, per dataset** (difference A − B in final test F1):

| # | A − B | question |
|---|---|---|
| P1 | fixed_rl − rand_filt | does the learned pick beat a uniform pick within the same filter, same budget? |
| P2 | rand_filt − random | does the entropy filter help? |
| P3 | dyn_rl − fixed_rl | does the dynamic-budget arm differ? (expected ≈ 0: its budget stays even) |
| P5 | sched − rand_filt | does replaying dyn_rl's budgets differ from the fixed budget? (expected ≈ 0, same reason) |
| P4 | fixed_rl − entropy, fixed_rl − random, dyn_rl − entropy, dyn_rl − random | the paper's main comparisons |
| B3 | coreset − random, fixed_rl − coreset | R1.5 |
| B2 | (R = 25) − (R = 100) and (R = 200) − (R = 100), for fixed_rl and dyn_rl, B2 runs only (DeepCrack: (R = 25) − (R = 50), with B1's R = 50) | does the RL need a large R? |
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

- **Q1 (answered, Kamil 9 Dec ~20:30):** keep `sched` and test it against `rand_filt` for comparison (contrast P5).
- **Q2 (answered, Kamil 9 Dec ~20:35):** 3 seeds (42, 123, 2026). With the BatchNorm fix the repeat spread is 0.04.
- **Q3 (answered, Kamil 9 Dec ~20:40):** core-set on all three datasets.
- **Q4 (answered, Kamil 10 Dec ~16:15):** B1 + B3 approved after the smoke read (9 Hamilton8 jobs, ≈ 24 H200-h).
- **Q6 (answered, Kamil 10 Dec ~16:45):** B2 + B4 approved (9 + 3 Hamilton8 jobs, ≈ 23 H200-h), before any Group B
  job had started.
- **Q5 (answered, Kamil 9 Dec ~22:00):** fixed pool for B2 (section 3), 12 more runs.

## 10. Code before launch (done 9 Dec, ~21:50; CPU tests in `scripts/revision/tests/`)

1. Per-image test counts at every curve point (`save_test_per_image`; `test_per_image.py`). The config fields
   `bn_recompute`, `save_test_per_image` and `val_reserve` were added to `config/config.py`: the loader silently ignores
   unknown keys, so without them the settings would have had no effect.
2. Nested R sizes with a fixed pool (`val_reserve`; CrackSeg9k folders; `test_rsizes.py`).
3. `coreset` arm (`test_coreset.py`); GPU smoke 19702626 pending.
4. `scripts/revision/make_configs_B.py` → `config/revision_B/{B1,B2,B3,B4}` (54 + 54 + 9 + 12 configs; B1 sched written
   by `make_sched_config.py --group B` after each dyn_rl). All load with no ignored keys.
5. `check_runs.py --group B` (V6–V8; `--stage B2`); tested on made-up runs (catches all five planted faults).

6. Hamilton8 job script `scripts/revision/run_B_ham.sbatch` (9 Dec ~22:45): one job per dataset × seed, so every arm of
   a dataset × seed runs on one cluster (V8); arms in order dyn_rl → sched (config written from that seed's dyn_rl) →
   the rest → coreset → full; a lock per run; `DRY=1` maps and lists without training (dry-run on the Hamilton8 login node
   passed for B1–B4 on all datasets). Submit plan `submit_B_ham.sh <B1B3|B2|B4>` prints the sbatch lines (submits only
   with `--submit`): 9 B1+B3 jobs (time limits DeepCrack 1 h, CrackSeg9k 3.5 h, OmniCrack30k 7.5 h, from Group A's H200
   times + ~50 %), 9 B2 jobs, 3 B4 jobs. Fetch: `fetch_ham_B.sh` → NCC `results/revision_B_ham/` (add-only; checkpoints
   stay on Hamilton8).

Code synced to Hamilton8. B1 + B3 are submitted after this file is committed (job IDs in the Notion run log and HANDOFF).

## 11. Noted, not part of Group B

- DeepCrack's official split: 4 of 102 name prefixes occur in both train and test (e.g. `11289-1…10` in train,
  `11289-1…11` in test; 10 names occur in both folders, with different bytes). These may be crops of the same photo.
  Not checked further; a photo-level check of DeepCrack could be a later addendum, as for CrackSeg9k.
