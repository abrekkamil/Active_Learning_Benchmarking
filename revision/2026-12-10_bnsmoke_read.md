# BatchNorm-fix smoke on Hamilton8: read (10 Dec 2026)

Addendum B (`revision/2026-12-09_addendum_B_bn_recompute.md`, 1b3c40b) set four pass criteria before the smoke ran.
This note reads them as written. Descriptive only; no arm is compared.

## Jobs
- 19702577 `random`, 19702578 `fixed_rl`, 19702626 `coreset` (the B3 arm, added 9 Dec ~22:00).
- All three: DeepCrack seed 42, Group B settings (`bn_recompute`, `save_test_per_image`), code 77a1cba.
- Hamilton8 gn1, one H200 NVL. All COMPLETED: 6:56, 1:28 and 1:12 min.
- `random` spent 5.5 min loading data before its first epoch (first job on the node); the other two found the files
  cached. The short times are real: every run finished 8 cycles and logged a final test F1.
- Fetched add-only to NCC `results/revision_bnsmoke_ham/`, logs to `results/revision_2026-12_ham/slurm/`.

## Criteria (addendum B)

| # | criterion | result |
|---|---|---|
| 1 | runs finish, `bn_recompute_time` logged every cycle | **pass** (9 of 9 training calls, 0.19–0.28 s each) |
| 2 | `random` picks the same images as Group A's `random` | **pass** |
| 3 | no cycle below test F1 0.5 | **pass** (lowest: random 0.641 at cycle 0, fixed_rl 0.627, coreset 0.590) |
| 4 | `random`'s per-cycle test F1 within 0.04 of the diagnosis's recomputed-statistics mean | **fails by 0.002** (largest gap 0.042, cycle 5) |

Group B checks (`check_runs.py --group B`): V1, V2, V4, V5, V6, V7, V8 all pass on the three runs (same 45-image
initial set, 738 main-model updates each, R = 50, per-image counts on 237 test images at all 9 points and pooled to
the logged final F1, all on Hamilton8).

## Diagnosis of criterion 4 (from the saved curves)

| cycle | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| diagnosis repeats, mean | 0.640 | 0.716 | 0.735 | 0.743 | 0.735 | 0.752 | 0.698 | 0.760 | 0.734 |
| diagnosis repeats, range | 0.002 | 0.016 | 0.018 | 0.043 | 0.066 | 0.044 | 0.034 | 0.033 | 0.040 |
| smoke | 0.641 | 0.728 | 0.750 | 0.751 | 0.761 | 0.710 | 0.710 | 0.729 | 0.728 |
| smoke − mean | +0.001 | +0.012 | +0.015 | +0.008 | +0.026 | −0.042 | +0.012 | −0.031 | −0.006 |

- The picks are the same as Group A (criterion 2) and cycle 0 matches to 0.001, so data, picks and the fix run as
  intended. The gaps change sign and average −0.001: no drift.
- The 0.04 in criterion 4 was the spread of the *final* F1 over the three repeats. Per cycle, the repeats themselves
  spread up to 0.066 (cycle 4) and 0.044 at cycle 5, where the smoke misses. At cycle 5 the smoke (0.710) is 0.017
  below the lowest repeat (0.727).
- My reading: GPU run-to-run noise of the size the repeats already show, not a fault. The criterion is not changed
  here; it failed as written. Kamil decides whether to go on to Group B.

## Also seen (descriptive)
- `fixed_rl` (0.627 at cycle 2) and `coreset` (0.590 at cycle 2) still dip by 0.06–0.10 in one cycle, much less than
  Group A's drops to 0.06. With 45–93 labelled images this is within the noise B1's three seeds will show.
- `coreset` picks differ from `random` from cycle 1 on (its curve departs after an identical cycle 0).
- Time per run on H200 after the cache is warm: about 1.5 min for DeepCrack.
