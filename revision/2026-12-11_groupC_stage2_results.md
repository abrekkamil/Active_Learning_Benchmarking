# Group C stage 2: simulator training results (descriptive)

Pre-registration `revision/2026-12-11_preregistration_groupC.md` + addendum A. Stage 2 is a simulator
(64 px images, a small U-Net with a quarter of the channels, a 2,000-image sub-pool or the whole pool if smaller).
Nothing here is a reading of the real loop: the pre-registered readings are stages 0, 1 and 3. The numbers below
are what the policies did in the simulator. The 95 % intervals are bootstraps over 32 paired evaluation episodes.

Settings: 20 updates × 64 episodes, warm-up 100 steps, 50 steps per cycle, λ = 0.1, the last update's policies.
Return per episode = (F1 on R at the end − F1 on R at the start) − 0.1 × labels / (8 × b0).
Reader: `scripts/revision/groupc_s2_look.py` → `results/revision_C/S2_ham/<dataset>_look/` (look.json, look.png).

## DeepCrack (job 19713773, 1 h 40 min, 32 CPUs; fetched 18:07, md5 of both policies match Hamilton8)

| arm (evaluation, 32 paired episodes) | return | F1 on R at the end | labels used of 48 | stopped early |
|---|---|---|---|---|
| EF even budget + filter choice | −0.004 | 0.823 | 48 | 0 % |
| ES even budget + learned choice | −0.003 | 0.824 | 48 | 0 % |
| BF learned budget/stop + filter choice | +0.020 | 0.781 | 16 | 94 % |
| BS both learned | +0.016 | 0.778 | 17 | 81 % |

Paired differences:
- BF − EF return +0.024 [+0.018, +0.030] (30/32 episodes); F1 on R −0.042 [−0.052, −0.032].
- ES − EF return +0.001 [−0.002, +0.005] (16/32): the learned image choice is no different from the filter.
- BS − BF return −0.004 [−0.010, +0.002] (12/32).

What the budget policy learned: it stops early. Share of "stop" decisions about 0.2–0.3 throughout; share of
"0.5×" rose from 0.18 to 0.43 and "2×" fell from 0.23 to 0.09. Labels used fell from 44 % to 34 % of the cap.
Training return rose from +0.006 (update 1) to +0.017 (mean of the last 5) and was still moving (not converged).

Why stopping wins here: in the simulator the whole budget (8 × b0 = 48 labels) raises F1 on R by 0.096,
and λ = 0.1 prices the whole budget at 0.1 F1. So labelling to the end is worth about nothing under this λ, and
stopping after the steep early part pays. This is what λ = 0.1 says; it is not a change to the plan. Whether the
same holds in the real loop is what stage 0 (stop room from the B1 curves) and stage 3 test.

## CrackSeg9k (job 19713774, 4 h 12 min) and OmniCrack30k (job 19713775, 4 h 26 min); fetched 20:40 / 20:53, md5 match

| dataset | arm | return | F1 on R at the end | labels used of the cap | stopped before the cap |
|---|---|---|---|---|---|
| CrackSeg9k | EF even + filter | +0.075 | 0.541 | 100 % | 0 % |
| | ES even + learned choice | +0.075 | 0.541 | 100 % | 0 % |
| | BF learned budget/stop + filter | +0.043 | 0.488 | 79 % | 84 % |
| | BS both learned | +0.070 | 0.515 | 79 % | 75 % |
| OmniCrack30k | EF | +0.143 | 0.288 | 100 % | 0 % |
| | ES | +0.147 | 0.292 | 100 % | 0 % |
| | BF | +0.122 | 0.257 | 90 % | 50 % |
| | BS | +0.116 | 0.245 | 84 % | 59 % |

Paired differences in return (32 episodes):
- CrackSeg9k: BF − EF −0.032 [−0.051, −0.013] (9/32); ES − EF +0.000 [−0.017, +0.020]; BS − EF −0.005 [−0.029, +0.019];
  BS − BF +0.027 [+0.001, +0.055].
- OmniCrack30k: BF − EF −0.022 [−0.053, +0.008]; ES − EF +0.003 [−0.027, +0.034]; BS − EF −0.027 [−0.058, +0.001];
  BS − BF −0.005 [−0.040, +0.031].

What the budget policy learned: here the even budget gains more F1 than λ charges (0.17 and 0.24 vs 0.10),
so labelling more pays. The policy moved that way: share of the cap used rose from 42 % to 82 % (CrackSeg9k) and
from 52 % to 79 % (OmniCrack30k); "stop" fell from about 20 % of decisions to about 5 %. After 20 updates it has
not caught up with the even budget: it still stops early in most episodes (often at cycle 7 or 8) and still picks
0.5× often. Training return was still rising on both.

## Across the three datasets (simulator, descriptive)

- The budget/stop policy learned the direction λ points to: stop early where the whole budget gains about λ
  (DeepCrack), label more where it gains more (CrackSeg9k, OmniCrack30k).
- It beat the even budget only on DeepCrack. On CrackSeg9k it was lower; on OmniCrack30k no clear difference
  (lower point estimate). With 20 updates it is not converged where the answer is "use everything".
- The learned image choice did not differ from the entropy filter on any dataset (ES − EF +0.000 to +0.003).
- These are simulator numbers. The pre-registered gate for stage 3 is stage 0 (stop room in the B1 curves) and
  stage 1 (schedule room); stage 3 GPU runs still need Kamil's approval after that gate.

Questions this raises for Kamil (not decided; any change needs a dated addendum before stage 3):
1. The evaluation and the stage 3 hook sample from the policy. A greedy policy (most likely action) would avoid the
   random early stops seen on CrackSeg9k/OmniCrack30k. The pre-registration says the action is sampled in training
   and does not say how the frozen policy acts in stage 3; the hook (`src/groupc/hook.py`) samples, as in training.
2. 20 updates was the fixed number; the return was still rising. More updates would be a change to the plan.
3. The image-choice policy shows no gain in the simulator; stage 3 arms ES/BS may add little.

Chart: `results/revision_C/S2_ham/summary.png` (`scripts/revision/groupc_s2_summary.py`).
