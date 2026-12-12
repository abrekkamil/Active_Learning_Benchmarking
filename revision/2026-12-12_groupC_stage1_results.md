# Group C stage 1: schedule room (results)

Pre-registration `revision/2026-12-11_preregistration_groupC.md` (af157fd), sections 2–3. Read Sat 12 Dec 07:37.
Jobs (NCC GPU, all COMPLETED 11 Dec 11:00 – 12 Dec 00:05): DeepCrack 1222593/96/99 (Turing, ~17 min each),
CrackSeg9k 1222594/97/1222600 (Turing, 2.6–3.6 h), OmniCrack30k 1222595/98/1222601 (A100, ~2.2 h).
27 runs: rand_filt with the even, front-loaded and back-loaded schedules, same total labels, seeds 42/123/2026.

Checks: `check_runs.py results/revision_C/S1 --prefix rvC_ --group B` → ALL CHECKS PASS (V1 same first set within
each dataset × seed; V2 same number of model updates; V4 same final labels; V5 R = 50/103/100; V8 all on NCC).
Reading: `groupc_read.py stage1 results/revision_C/S1 --out results/revision_C/S1_read/stage1.json`.
Chart: `results/revision_C/S1_read/stage1.png` (`scripts/revision/groupc_s1_chart.py`).

Labels are equal across schedules, so U(schedule) − U(even) = difference in final test F1. Interval: 95 % bootstrap over
test images, averaged over seeds. Word: "higher"/"lower" only if all 3 seeds agree and the interval excludes 0.

| contrast | difference | 95 % interval | per seed (42, 123, 2026) | word |
|---|---|---|---|---|
| DeepCrack front − even | −0.029 | [−0.035, −0.023] | −0.011, −0.082, +0.007 | no clear difference |
| DeepCrack back − even | −0.023 | [−0.028, −0.017] | −0.052, −0.008, −0.007 | **lower** |
| CrackSeg9k front − even | +0.017 | [+0.012, +0.023] | +0.024, +0.038, −0.011 | no clear difference |
| CrackSeg9k back − even | −0.021 | [−0.027, −0.014] | −0.011, −0.096, +0.046 | no clear difference |
| OmniCrack30k front − even | +0.019 | [+0.010, +0.029] | −0.020, −0.022, +0.099 | no clear difference |
| OmniCrack30k back − even | −0.176 | [−0.183, −0.168] | −0.118, −0.473, +0.063 | no clear difference |

## What it says

- **No schedule shape beats the even budget on any dataset.** Front-loaded is the best point estimate on CrackSeg9k
  and OmniCrack30k, but in each case one seed goes the other way.
- Back-loaded is lower on DeepCrack and the worst point estimate everywhere. On OmniCrack30k seed 123 the
  back-loaded run fell to F1 0.033 at the last cycle (0.161 the cycle before). This is reported as is, not removed.
- The test-image intervals are narrow compared with the spread between seeds. The seed rule decides the word.

## Gate (pre-registration section 3)

Room for π_B exists if any S0 or S1 contrast is "higher". **S1: none is.** S0 (stop room from the B1 curves) is not
read yet: B1 seeds 123 and 2026 are still queued on Hamilton8. If S0 also shows none, the π_B arms (B+F, B+S, Bg+F)
are still run if compute allows, and the paper may only say the learned budget "matched" fixed schedules, with the gate
result reported first.

## Stage 3 submitted (Sat 12 Dec 18:14)

- Hook smoke on GPU passed (NCC 1223413, Turing, 11:22–11:27; DeepCrack s42, 3 short cycles; output `results/revision_C/S3_smoke/rvC3_smoke_1223413.out`). B+S sampled x1.0, x0.5, x2.0; Bg+F took x0.5 every cycle (as the greedy policy did in the simulator); `history.groupc` saved with `act`, budgets match `cycle_budget`. A stop was not reached in the smoke.
- Kamil approved stage 3 ("submit them"). 9 NCC jobs, one per dataset x seed, arms ES BF BS BgF in turn (`scripts/revision/run_C3_ncc.sbatch`), same GPU types as stage 1 (DeepCrack, CrackSeg9k Turing; OmniCrack30k A100): DeepCrack 1223781/82/83, CrackSeg9k 1223784/85/86, OmniCrack30k 1223787/88/89 (seeds 42/123/2026). Forecast start 13 Dec ~02:45–06:30.
