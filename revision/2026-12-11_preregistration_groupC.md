# Pre-registration: CACAIE revision, Group C · learned labelling budget, stop and image choice (drafted 11 Dec 2026 ~10:50; pre-registered 11 Dec 2026 ~11:00)

**Status: PRE-REGISTERED.** Kamil approved it on 11 Dec ~10:58 ("Approve, λ = 0.1"). The text is the draft's
(`2026-12-11_preregistration_groupC_DRAFT.md`, 5ad4c31) with only this header and section 7 updated. It is committed
before any Group C job is submitted. Approved: Q1 λ = 0.1; Q2 stage 1 (27 runs, ≈ 26 Turing-h on NCC). Stage 2 runs on
CPU only. Stage 3 GPU time needs its own approval after the gate. Q4 not answered: Group B keeps its order on Hamilton8.

Two corrections to the draft before this commit, both before any Group C run: CrackSeg9k's b0 is 144 (the draft said 148;
read from the B1 rand_filt log), and the rounding rule (the draft's "half up, last cycle absorbs" gave DeepCrack an empty
last cycle).

Stage 1 runs: one NCC job per dataset × seed, running the even, front and back arms in turn on one GPU (so every
stage-1 contrast is within one GPU); shared first sets in `results/revision_C/initial_sets` (addendum E), seed 42 seeded
from Group B's Hamilton8 files.

**Why.** The published dynamic-RL budget never moved (deterministic head, no valid policy gradient, 8 updates per run;
`2026-12-09_dynrl_budget_check.md`). Professor Jelena and Kamil (meeting 11 Dec) want a version that does move, tested
before the next meeting on Tue 15 Dec after 14:00. Kamil (11 Dec): **two policies**, one for budget and stop, one for
choosing images. The literature check (`2026-12-11_litreview_learned_budget_stop.md`) found no method that learns the
per-round budget and the stop point jointly with labelling cost in the reward; the closest, ABAS-RAL, learns the batch
size only (DQN, fixed stop, classification). So the claim, if it holds, is "to our knowledge", for the combination.

**What had been seen when this was written:**
- Group A (seed 42, all arms, 3 datasets), read descriptively (`2026-12-09_groupA_read.md`), including the per-cycle
  OmniCrack30k curves of dyn_rl, fixed_rl, random, rand_filt and their pick overlap (dyn_rl vs fixed_rl: 16 of 283
  shared in cycle 1).
- Group B seed 42 (B1 + B3, all 3 datasets): validity checks only (`check_runs --group B`), not read; one early look
  at DeepCrack fixed_rl's curve (one-cycle dips to 0.52 and 0.46). OmniCrack30k dyn_rl and rand_filt seed 42 failed V1
  and are being rerun (addendum E).
- The literature review above.
- Nothing else of Group B and nothing of Group C.

Everything in the Group A and Group B pre-registrations holds unless changed here: datasets and splits (DeepCrack;
CrackSeg9k photo-grouped split; OmniCrack30k dedup, **kept as the third dataset, Professor Jelena 11 Dec**), the reward
set R charged to the budget, `bn_recompute`, equal optimiser steps per cycle, the shared first labelled set
(addendum E), 8 cycles, the final model of each cycle, per-image test counts.

## 1. The two policies

**π_B: budget and stop.** Once per cycle, before images are chosen.
- State (8 numbers, all from training data and R, never test): cycle index / 8; labelled fraction; remaining budget
  fraction; current F1 on R; last change of F1 on R; mean and spread of entropy over the shortlist; mean predicted
  crack fraction over the shortlist.
- Action, **sampled** from a categorical: {stop, 0.5, 1, 1.5, 2} × b0, where b0 is the even per-cycle budget of Group B
  (DeepCrack 6, CrackSeg9k 144, OmniCrack30k 279; read from the Group B / Group A rand_filt logs). Capped by the remaining budget (total cap 8 × b0, as Group B).
  The run ends at "stop", when the budget is used, or after cycle 8.
- Log-probability of the sampled action is used in the gradient (unit test: the gradient depends on the action taken).

**π_S: image choice.** Given the budget k from π_B, picks k images from the shortlist (the 40 % of the pool with the
highest entropy under the frozen oracle encoder, as in Group B).
- Per-image features: the existing RL state of each image (as in the paper's policy network).
- k images are **sampled** without replacement (Gumbel top-k); the log-probability is the Plackett-Luce one
  (unlike the paper's sum of single-draw terms; R1.6).

**Reward (shared by both).** r_t = ΔF1_R(t) − λ · n_t / (8 · b0), where n_t is the number of images labelled in cycle t.
The return of a run is F1_R(end) − F1_R(start) − λ · (labels used / full budget). **λ = 0.1** (the whole budget is worth
0.1 F1); no published exchange rate exists (literature review), so other λ are secondary only.

**Training.** REINFORCE with a moving-average baseline, separate Adam optimisers, a small entropy bonus. Both policies
are trained on many **cheap simulated runs**, not inside one real run:
- 64 px images, the same U-Net, steps per cycle scaled down (exact numbers fixed in the smoke test, section 6, before
  any training run);
- each training episode draws a random sub-pool of 2,000 images from the dataset's **training pool** (DeepCrack: whole
  pool), uses that dataset's R for the reward, never the test set;
- per dataset: up to 1,280 episodes (20 updates × 64 episodes per update), on Hamilton8 CPU (shared partition).
- Primary: one pair of policies per dataset (trained on that dataset's pool). Secondary, after 15 Dec: leave one
  dataset out (train on two, deploy on the third).
- The policies are then frozen and used in full-size runs (stage 3).

**Movement check (required).** On the training episodes and in stage 3, report the distribution of budgets chosen and
stop cycles. If π_B picks the same action in ≥ 95 % of cycles, it is reported as "did not learn a schedule", whatever its
score.

## 2. Stages

| stage | what | runs | where | when |
|---|---|---|---|---|
| 0 · stop room | From the finished B1 curves (rand_filt, fixed_rl; all seeds): utility U_λ(k) of stopping after cycle k, with k chosen on R (not test) | none | NCC login, read only | after B1 completes (forecast 12 Dec) |
| 1 · schedule room | rand_filt with three fixed schedules: even, front-loaded, back-loaded (same total) | 3 × 3 datasets × 3 seeds = 27 | NCC GPU (Turing or A100) | from 11 Dec evening |
| 2 · policy training | simulator, smoke test, then π_B and π_S per dataset | CPU only | Hamilton8 shared CPU | 12–14 Dec |
| 3 · full test | frozen policies in full-size runs: E+S, B+F, B+S (+ E+F from stage 1) | 3 × 3 × 3 = 27 new | NCC GPU (same cluster as stage 1's E+F) | 14–15 Dec, continues after |

Schedules (multiples of b0 for cycles 1–8): front-loaded [2, 1.5, 1.25, 1, 0.75, 0.75, 0.5, 0.25]; back-loaded the
reverse; even all 1. Rounding: each entry is rounded down, then the remaining images go one each to the cycles with the largest
remainders (ties: earliest cycle), so the total is exactly 8 × b0 and no cycle is empty. Back-loaded = the rounded
front-loaded list reversed. Implemented with the existing
`budget_schedule` option (as the `sched` arm), so stage 1 needs no new code.

Arms of stage 3 (E = even budget, B = π_B; F = random from the filtered pool, S = π_S):
- **E+F** = rand_filt with even budget (stage 1's even arm, same cluster);
- **E+S** = even budget, learned image choice;
- **B+F** = learned budget and stop, random choice within the shortlist;
- **B+S** = both policies (the full method).

Group B's fixed_rl (published static RL, B1) is a reference only (other cluster; descriptive).
Planned after 15 Dec, own addendum: ABAS-RAL-style DQN batch size with a fixed stop; stabilizing-predictions stop;
the cost-based stop rule of Pullar-Strecker et al.; leave-one-dataset-out policies.

## 3. Reading rule

Validity checks: V1–V8 of Group B where they apply (V5: R size as Group B; V8: all Group C arms of a dataset × seed on
one cluster), plus V9: budgets used per cycle are logged and sum to labels used; V10: the gradient unit test passes on
the code version used.

**Primary measure:** U = F1_test(model at stop) − λ · (labels used / (8 · b0)), λ = 0.1. For arms with the even budget
and no stop, U = final F1 − 0.1.

**Stage 0 and 1 (the gate):**
- S0: U(stop at the R-chosen cycle) − U(end), per dataset, rand_filt and fixed_rl curves.
- S1: U(front) − U(even), U(back) − U(even), per dataset (equal labels, so this is a difference in final F1).
- **Room for π_B exists** if any S0 or S1 contrast is "higher" on at least one dataset. If none is, π_B arms (B+F, B+S)
  are still run if compute allows, but the paper may only say that the learned budget "matched" fixed schedules, and the
  gate result is reported first.

**Stage 3 contrasts, per dataset:**

| # | A − B | question |
|---|---|---|
| C1 | B+F − E+F | does the learned budget and stop help, with a neutral image choice? |
| C2 | E+S − E+F | does the learned image choice (trained over many episodes) beat random within the shortlist? |
| C3 | B+S − E+F | does the full method beat the baseline? |
| C4 | B+S − B+F | does the learned image choice add anything on top of the learned budget? |

**Words** as Group B: "higher" if the difference is positive for all 3 seeds **and** the 95 % bootstrap interval over
test images is above 0 (1,000 resamples; F1 from pooled per-image counts; the cost term is fixed per run and enters each
resample unchanged); "lower" the other way; otherwise "no clear difference". No correction for multiple contrasts; every
contrast is reported.

**Secondary (descriptive):** final F1 alone; labels used; stop cycle; budgets chosen; U for λ = 0.05 and 0.2; training
curves of the simulator; E+S vs Group B fixed_rl.

**Before Tue 15 Dec:** whatever has all 3 seeds is read by this rule; anything with fewer seeds is shown as
"descriptive, incomplete" and not given a word.

## 4. Compute (needs Kamil's approval per stage)

Per-run Turing-hours as in Group B (rand_filt-like: DeepCrack 0.15, CrackSeg9k 1.02, OmniCrack30k 1.72).

| stage | runs | Turing-h | ≈ H200-h |
|---|---|---|---|
| 1 | 27 | ≈ 26 | ≈ 7.5 |
| 2 | CPU only | — (≈ 200–400 CPU core-hours on Hamilton8 shared) | — |
| 3 | 27 | ≤ 26 (less if π_B stops early) | ≤ 7.5 |
| **total GPU** | 54 | ≤ 52 | ≤ 15 |

Where: Hamilton8 GPUs are full with Group B until about 15 Dec. NCC forecasts (11 Dec 10:45): a Turing GPU on
`gpu-bigmem` from about 20:35 today, an A100 from 12 Dec 07:00, an H200 from 12 Dec 14:45. NCC allows 4 GPUs at once,
1 per job. Disk: NCC home has about 50 GB free; Group C keeps `save_cycle_ckpts` off (final model only).
Option for Kamil: hold the pending B2 jobs on Hamilton8 (`scontrol hold`) so stage 3 can use Hamilton8 earlier; B2
then finishes later.

## 5. What could go wrong (written before any result)

- **No room.** The agentic-AL project's RL loop room check found +0.0034 (bar 0.005), mostly from stopping early, which a
  fixed rule does. Stage 0/1 test this first.
- **Simulator gap.** Policies trained at 64 px with few steps may not carry over to 256 px runs. The state uses only
  scale-free numbers; stage 3 is the real test.
- **Reward noise.** R has 50–103 images; F1 on R jumps between cycles. 64 episodes per update average this out more than
  the paper's single run.
- **Time.** Stage 3 for OmniCrack30k may not finish by Tuesday.

## 6. Code before launch

- Stage 1: configs only (`budget_schedule`), from `make_configs_B.py` with a `--group C` option; NCC job script.
- Stage 2: `src/groupc/` (simulator with pool tensors cached at 64 px in memory; π_B, π_S; REINFORCE trainer; gradient
  unit test; smoke test on DeepCrack, 2 updates × 4 episodes); Hamilton8 CPU array script.
- Stage 3: a `groupc` strategy in the AL loop that loads the frozen π_B / π_S; logs budgets, stop cycle and U.
- `check_runs.py --group C` (V9, V10).
- All CPU-tested before any GPU job, as for Group B.

## 7. Answers (Kamil, 11 Dec ~10:58)

- Q1: λ = 0.1 as primary. **Yes.**
- Q2: stage 1 approved (27 runs, ≈ 26 Turing-h on NCC).
- Q3: stage 2 is CPU only (Hamilton8 shared); stage 3 GPU time is asked for after the gate.
- Q4: not answered; Group B keeps its order on Hamilton8.
