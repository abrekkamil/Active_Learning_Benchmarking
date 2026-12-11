# Group C stage 2: smoke test and the simulator numbers (11 Dec 2026, 13:45)

Addendum A3 leaves warm-up and steps per cycle to the smoke test. Smoke: NCC CPU job 1222588, DeepCrack, 2 updates ×
4 episodes, 4 workers × 2 threads, warm-up 100 steps, 50 steps per cycle (`results/revision_C/S2_smoke/deepcrack_w100_s50/`).

- Code runs end to end: episodes, REINFORCE update, saved policies, evaluation of EF / ES / BF / BS.
- F1 on R at 64 px rises with labels (episode means ≈ 0.73–0.75 at the start, ≈ 0.75–0.82 at the end), so the
  reward carries signal at these settings.
- Time: ≈ 70 s per even-budget episode on 2 cores (stopped episodes 25–40 s).
- After 2 updates the budget policy already uses all five actions (stop chosen in 50–75 % of episodes). This is the
  untrained policy plus noise, not a result.

**Fixed for every dataset:** warm-up 100 steps, 50 steps per cycle, width 16, sub-pool 2,000, λ = 0.1, 20 updates × 64
episodes. Not tuned on any result: this is the only setting tried.

**Training jobs (Hamilton8 shared CPU, 32 cores, 16 workers):** DeepCrack 19712560, CrackSeg9k 19712561, OmniCrack30k
19712562 (code 02e998d), output `results/revision_C/S2/<dataset>/` on Hamilton8. Fetch add-only. (A first submission
at 64 cores, 19712555–57, was cancelled before it started: it would have started 1.5 h later.)

## 11 Dec 16:21: first stage 2 jobs cancelled (CPU pinning), fixed, resubmitted

- Jobs 19712560–62 ran ~30× too slowly: one policy update took 7,143 s on DeepCrack (20 needed).
- Cause, proved on the running job (`taskset -cp` on every process): all 16 workers were pinned to core 0.
  Hamilton8 sets `OMP_PROC_BIND=spread` and `OMP_PLACES=cores`; the OpenMP runtime pinned the parent, and the
  forked workers inherited its mask. `sstat` agreed: ~2 cores of CPU time over the whole job.
- Fix (21efb06): the job script unsets both variables; the training script records the job's CPUs before torch
  loads, restores them in each worker, logs the number per update (`ncpu_min`), and refuses to start with too few.
- Test job 19713626 (test queue, DeepCrack, 1 update × 16 episodes): `ncpu_min` 32, 48 s per episode (as the
  NCC smoke, 45 s). Its numbers are a code test only and are not read.
- The cancelled jobs' partial output moved, not deleted: `results/revision_C/_failed_S2_cpu_pinning_20261211/`
  (Hamilton8). Only update 0 of DeepCrack had finished; it is not read.
- Resubmitted with the same settings: DeepCrack 19713773 (limit 5 h), CrackSeg9k 19713774 and
  OmniCrack30k 19713775 (limit 10 h each, because their simulated pool is 2,000 images, not 250).
