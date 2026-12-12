# Group C, addendum B: greedy vs sampled policies

Written Fri 11 Dec 2026, after the stage 2 simulator results and before any greedy run. Pre-registration
`revision/2026-12-11_preregistration_groupC.md`, addendum A (simulator).

**What had been seen when this was written.** The stage 2 simulator results
(`revision/2026-12-11_groupC_stage2_results.md`). In the simulator evaluation, the frozen budget/stop policy π_B
**samples** its action. It often stopped early by chance on CrackSeg9k and OmniCrack30k, where using the whole budget
pays. Its return was below the even budget on CrackSeg9k and not clearly different on OmniCrack30k. On DeepCrack it was
higher. No greedy policy has been run anywhere. Stage 0, stage 1 and stage 3 results had not been seen: stage 1 jobs
were queued or running; stage 0 waits for B1.

**Why.** Kamil asked to see greedy policies and to know which way of acting is better. The pre-registration says the
action is sampled in training. It does not say how the frozen policy acts in stage 3. The stage 3 hook samples.

## B1. Definitions

- **Sampled** (as in training): π_B draws its action from its softmax; π_S picks k images by Gumbel top-k on its scores.
- **Greedy**: π_B takes its most likely action (ties: the first); π_S takes the k highest scores (no noise).
- Training is unchanged. Both ways use the same frozen stage 2 policies (`results/revision_C/S2_ham/<dataset>/pi_*.pt`,
  last update).
- Code: `act = "sample" | "greedy"` in `src/groupc/sim.py` (`episode`); `groupc_act` in the config for the hook
  (`src/groupc/hook.py`). The default is `"sample"`, so every arm already planned runs as before.

## B2. Part 1: simulator comparison (CPU, Hamilton8)

- Per dataset, 7 arms, **64 paired episodes** (same seeds for every arm; seeds 2·10⁸ + e, not used before):
  EF (reference), ES-sample, ES-greedy, BF-sample, BF-greedy, BS-sample, BS-greedy. Same simulator settings as
  stage 2 (warm-up 100, 50 steps, width 16, sub-pool 2,000, λ = 0.1).
- Measure: episode return (ΔF1 on R − 0.1 × labels / cap), as stage 2.
- **Contrasts per dataset:** G1 BF-greedy − BF-sample; G2 BS-greedy − BS-sample; G3 ES-greedy − ES-sample;
  also BF-greedy − EF and BS-greedy − EF.
- **Words** (simulator only): "higher" if the 95 % bootstrap interval of the mean paired difference (64 episodes,
  2,000 resamples, seed 20261211) is above 0; "lower" if below; otherwise "no clear difference".
- **Movement check:** for greedy π_B, report the share of each action and the stop cycles. A greedy policy is
  deterministic given its state, so it may pick one action almost always. If it picks the same action in ≥ 95 % of
  cycles, it is reported as "greedy collapses to one action", whatever its score.
- Script `scripts/revision/groupc_eval_act.py`; job `scripts/revision/run_groupc_evalact_ham.sbatch` (shared CPU,
  32 cores, limit 3 h). Output `results/revision_C/S2_act/<dataset>/eval_act.json`, fetched add-only to NCC
  `results/revision_C/S2_act_ham/`.
- Cost: CPU only, about 1–2 hours per dataset.

## B3. Part 2: the real loop (stage 3, GPU, needs Kamil's approval with stage 3)

- New arm **Bg+F**: greedy π_B, random choice in the shortlist. Config as B+F with `groupc_act: greedy`. Same seeds
  (42, 123, 2026), same cluster as the other stage 3 arms of that dataset (V8).
- New contrast **C5 = Bg+F − B+F** per dataset (greedy vs sampled in the real loop). Also reported: **C6 = Bg+F − E+F**
  (as C1, with the greedy policy).
- Optional arm **Bg+Sg** (both greedy) with C7 = Bg+Sg − B+S, only if Kamil approves the extra runs.
- Measure, words and checks as the pre-registration section 3 (U with λ = 0.1; "higher" only if all 3 seeds agree and
  the test-image bootstrap interval excludes 0; V1–V10; movement check).
- Cost: 9 runs for Bg+F ≈ 8.7 Turing-h at most (per run DeepCrack 0.15, CrackSeg9k 1.02, OmniCrack30k 1.72; less if it
  stops early). Bg+Sg would add the same again.

## B4. How "which one is better" is answered

- In the simulator: G1/G2 per dataset (part 1). This is a cheap first answer, not the real one.
- In the real loop: C5 per dataset (part 2). This is the answer for the paper.
- Nothing in part 1 changes which arms run in stage 3. Part 1 is read and reported whatever it shows.
- If greedy and sampled disagree across datasets, the paper reports both by dataset. It does not pick one after seeing
  the results.

## B5. Decision, Sat 12 Dec 07:37 (Kamil)

Seen when this was decided: part 1 results (`revision/2026-12-12_groupC_addendumB_part1_results.md`): the greedy
budget policy collapses to one action (0.5× on DeepCrack and OmniCrack30k, 1× = even on CrackSeg9k). No stage 0,
stage 1 or stage 3 result had been read.

Kamil chose option (a): **Bg+F runs as written in B3, all 9 runs** (3 datasets × seeds 42, 123, 2026), contrasts C5
and C6 as in B3. On CrackSeg9k, Bg+F is expected to act as the even budget; it is run anyway and reported as such.
The optional Bg+Sg arm is not run (part 1: greedy image choice was lower or no different). Stage 3 GPU time,
including these 9 runs, still needs Kamil's approval after the gate (pre-registration section 4).
