# Addendum F: move Group B2, B4, B5 from Hamilton8 to NCC

Drafted Sun 13 Dec 2026, 22:26 (draft kept as `2026-12-13_addendum_F_groupB_to_NCC_DRAFT.md`). **Approved by Kamil
on 13 Dec, about 22:32: "All, incl. B5"** (F1–F3, all 23 jobs, ≈ 106 GPU-h). F4 (B6 on Hamilton8 CPU) was not
answered, so it is not done. Nothing new had been seen between the draft and the approval.

**What had been seen when this was drafted:**
- Group B: B1 and B3 results are in and read (except OmniCrack30k seed 42 dyn_rl and rand_filt, rerun pending).
- Group C stages 0–3 are read.
- No B2, B4, B5 or B6 run has started, and none has been read.

**Why:** Hamilton8's only GPU node (gn1) has been drained since an epilog error (seen 13 Dec 22:20). These jobs are
pending there and have not started: 19709440 (B1 rerun), 19707347–58 (B4, B2) and 19707464 (B5 smoke). Without a move,
none of them is in by the meeting on Tue 15 Dec 14:00.

## F1. What moves, and what stays

The pre-registration's rule V8 says that all arms of a dataset × seed that are compared run on one cluster.

| part | runs | moves to NCC? | V8 |
|---|---|---|---|
| B2, CrackSeg9k and OmniCrack30k | 48 | yes | All R sizes run inside B2 (fixed pool), so the whole contrast is on NCC. |
| B2, DeepCrack | 6 + **6 new** | yes, with new R = 50 runs | Its contrast R25 − R50 used B1's R = 50 (Hamilton8). **New:** fixed_rl and dyn_rl at R = 50 are rerun on NCC as `rvB2_deepcrack_R50_*` (copies of the B1 configs), so the contrast stays on one cluster. Its pool equals B1's, so it also copies B1's DeepCrack first-set files. |
| B4, CrackSeg9k | 12 + **6 new** | yes, with new 5-epoch runs | Its contrasts (2 − 5, 15 − 5 epochs) used B1's 5 epochs (Hamilton8). **New:** fixed_rl and dyn_rl at 5 oracle epochs are rerun on NCC as `rvB4_crackseg9k_pg_oe5_*`. B4 copies B1's shared first-set files (`results/revision_B_ham/initial_sets/crackseg9k_*`) so it starts from the same images as B1. |
| B5 smoke, then B5 | 2, then 72 | yes | Addendum C already allows NCC ("or runs on NCC if a GPU frees first"). One job per level × seed. |
| B1 rerun (OmniCrack30k s42, 2 runs) | 2 | **no** | The other 6 arms of that seed ran on Hamilton8. It waits for gn1; if it is not back by Tue, those two contrasts stay "pending" at the meeting. |
| B6 (inference on B1 checkpoints) | — | **no** (checkpoints, 43 GB, are on Hamilton8; NCC has 24 GB free) | Option F4. |

Nothing else changes: same configs, code, reading rules and checks. The B2 and B4 readers compare only runs inside
each part, so B1's Hamilton8 runs are not used in any B2 or B4 contrast.

## F2. GPUs, time and order (NCC, `gpu-bigmem`, 1 GPU per job, up to 4 at once)

Run times measured here: on TITAN RTX (Turing) a CrackSeg9k run takes about 1.0–1.1 h, DeepCrack 0.1 h. An OmniCrack30k
run takes 0.7 h on A100 and about 1.7 h on Turing. On H200 the RL arms take the same time as rand_filt, so the Turing
figures apply.

| job | runs per job | GPU | per job | jobs | GPU-h |
|---|---|---|---|---|---|
| B4 CrackSeg9k (oe2, oe5, oe15 × fixed_rl, dyn_rl), one per seed | 6 | Turing | ≈ 7–9 h (limit 14 h) | 3 | ≈ 25 |
| B2 DeepCrack (R25, R50 × 2 arms), all 3 seeds in one job | 12 | Turing | ≈ 1.5 h (limit 3 h) | 1 | ≈ 1.5 |
| B2 CrackSeg9k (4 R × 2 arms), one per seed | 8 | Turing | ≈ 8–9 h (limit 14 h) | 3 | ≈ 26 |
| B2 OmniCrack30k (4 R × 2 arms), one per seed | 8 | A100, or Turing if no A100 | ≈ 6 h A100 / 14 h Turing (limit 20 h) | 3 | ≈ 18 A100 |
| B5 smoke (m8, random + coreset) | 2 | Turing | ≈ 0.5 h (limit 1 h) | 1 | 0.5 |
| B5 (6 arms), one per level × seed, after the smoke passes | 6 | Turing | ≈ 3 h (limit 6 h) | 12 | ≈ 35 |
| **total** | 152 (12 new) | | | 23 | **≈ 106 GPU-h** |

The order follows what the meeting needs: B4 and B2 DeepCrack first (small; they answer minor comment 8 and part of
R2.4). Then B2 CrackSeg9k, then B2 OmniCrack30k, with the B5 smoke in between. Full B5 runs last.

Forecasts (`sbatch --test-only`, 13 Dec 22:20): a Turing GPU from 23:24 tonight; an A100 from Mon 14 Dec 13:31; an H200
not before Tue 03:50. With 4 Turing GPUs, B4, B2 DeepCrack and B2 CrackSeg9k should be done by about Mon evening. B2
OmniCrack30k should be done by Tue morning. B5 is unlikely to finish before the meeting.

Disk: B2, B4 and B5 save only the final model (about 110 MB per run, as in Group C stage 3), about 17 GB for 152 runs.
NCC home has 24 GB free, so the checkpoints of B5 may have to move to Hamilton8 `/nobackup` after its reading.

## F3. Hamilton8 jobs

Once a part is submitted on NCC, its pending Hamilton8 jobs are cancelled before they can start: 19707347–58 (B4,
B2) and 19707464 (B5 smoke). The Hamilton8 locks are separate from NCC's, so a run left in both queues would run twice.
19709440 (B1 rerun) stays.

## F4. Option: B6 on Hamilton8 CPU

The CPU nodes of Hamilton8 work. `b6_infer.py` falls back to the CPU. Its W1 check (re-inference agrees with the logged
counts) was already passed on CPU (addendum D, 10 Dec: 3/3 smoke checkpoints). Part 4 could run now as one CPU job on
the 70 finished B1+B3 checkpoints, and later on the 2 rerun ones. Estimated 3–6 h on one shared node. Addendum D says
"after every B1 + B3 job has finished", so this needs Kamil's OK.

## F5. Questions for Kamil (answered: question 1 = all, incl. B5; question 2 not answered)

1. Approve F1–F3 (≈ 106 GPU-h on NCC, 23 jobs, 12 new runs)? Or only the parts needed by Tuesday: B4 + B2, ≈ 71 GPU-h,
   10 jobs.
2. B6 on Hamilton8 CPU now (F4)?

## F6. Done before submission (13 Dec, after the approval)

- 12 new configs: `config/revision_B/B2/rvB2_deepcrack_R50_{fixed_rl,dyn_rl}_s{42,123,2026}.yaml` (copies of the R25
  configs with `val_count: 50`; same settings as B1 apart from `val_reserve: 50`, which leaves the same 250-image pool)
  and `config/revision_B/B4/rvB4_crackseg9k_pg_oe5_*.yaml` (copies of the oe15 configs with `oracle_epochs: 5`; same
  settings as B1).
- First-set files for CrackSeg9k and DeepCrack copied from Hamilton8's B1 (`results/revision_B_ham/initial_sets/`) to
  `results/revision_B/initial_sets/` (md5 match).
- B5 starts only after its smoke passes (addendum C section 9, item 7: both runs finish; V1, V5, V6, V7, V9 pass).

## F7. Submitted (13 Dec)

- 22:34: B5 smoke 1225116, B4 1225117–19, B2 DeepCrack 1225120, B2 CrackSeg9k 1225121–23, B2 OmniCrack30k 1225124–26.
  Hamilton8 jobs 19707347–58 and 19707464 cancelled before they started; 19709440 (B1 rerun) stays.
- 22:44: B5 smoke COMPLETED (9.5 min, TITAN RTX). `check_runs.py results/revision_B/B5smoke --prefix rvB5smoke_
  --group B --stage B5`: ALL CHECKS PASS (V1 same 64 first images, V5 R 103 and pool 1,288, V6/V7, V8 all on NCC, V9).
  Both runs finished, so the smoke passes (addendum C section 9, item 7). Its F1 values (2 cycles × 5 steps) are not
  read.
- ~22:40: Kamil, on the forecast that not all runs finish before Tue 15 Dec 14:00: "Keep everything queued" (whatever
  finishes before the meeting is shown; the rest lands after it).
- 23:04: B5 submitted, 12 jobs (one per level × seed, all 6 arms, Turing, 8 h limit): 1225143–54. Job list
  `results/revision_B/submitted_NCC_20261213.txt`.

## F8. Correction (13 Dec, 23:05): B4 does not start from B1's first images

F1 and F6 said B4 would start from B1's first set (files copied from Hamilton8). It does not. The key of a first-set
file includes a hash of the pool list, and CrackSeg9k's pool is listed in a different order on NCC than on Hamilton8
(the directory-order difference found on 10 Dec, addendum D). So the NCC runs did not find the copied files
(`..._81d4fe3d692d.json`) and computed their own (`crackseg9k_simple_diversity_n361_s{42,123}_5318edfc8a67.json`).
Within one seed, every B4 run shares that NCC file (V1 is checked as usual). Every B4 contrast is inside B4 on NCC,
with the 5-epoch reruns as the reference, so no contrast changes. The same will hold for B2 DeepCrack. The copied
files stay where they are, unused. Seen when written: the first cycles of B4 seeds 42 and 123 (logs only; no result).

## F9. Hamilton8 V100s (13 Dec, 23:42; Kamil: "Yes move plz")

**Seen when written:** nothing new of B2, B4, B5 (no result); B6 running on CPU, not read.

- Why gn1 cannot be used: drained with "Epilog error" at 12 Dec 01:32:04, the second our job 19706844 ended (that job
  finished normally). It waits for the admins. Hamilton8's second GPU node, cn7g01 (8× V100 32 GB, same `cuda`
  partition), works: test 19737157 (the two B5 smoke runs, test output only, not read) ran at once in 8 min.
- Bede: all working GH200 nodes busy, 150 jobs waiting; not used.
- **Moved to Hamilton8 V100:** NCC jobs 1225120–23 (B2 DeepCrack, B2 CrackSeg9k) cancelled before they started; the
  R50 DeepCrack configs synced (md5 match). Hamilton8 jobs (`run_B_ham.sbatch`, `--gres=gpu:v100:1`): B1 rerun
  19737244 (OmniCrack30k s42 dyn_rl + rand_filt; replaces 19709440, cancelled); B2 DeepCrack 19737245–47 (one per
  seed: R25, R50 × fixed_rl, dyn_rl); B2 CrackSeg9k 19737248–50 (one per seed, all 8 runs).
- V8 holds: every B2 job covers a whole dataset × seed on Hamilton8; the B1 rerun is on Hamilton8 like the other arms
  of OmniCrack30k s42, and loads the shared first-set file made there. **Caveat:** these two runs use a V100, the other
  six arms of that seed an H200. V8 is per cluster, so the rule is met; the GPU type is reported beside the reading.
- Still on NCC: B4 (1225117–19), B2 OmniCrack30k (1225124–26), B5 (1225143–54).
