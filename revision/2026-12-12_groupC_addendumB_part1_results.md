# Group C addendum B, part 1: greedy vs sampled policies in the simulator (results)

Design: `revision/2026-12-11_groupC_addendum_B_greedy_vs_sampled.md` (dc5ef3e, written before any greedy run).
Jobs (Hamilton8 shared CPU, 32 CPUs each, commit dc5ef3e): DeepCrack 19720915 (1 h 17 min), CrackSeg9k 19720916
(1 h 44 min), OmniCrack30k 19720917 (2 h 9 min). Fetched add-only to `results/revision_C/S2_act_ham/` on 12 Dec 00:40;
md5 of every `eval_act.json` matches Hamilton8. Chart `results/revision_C/S2_act_ham/greedy_vs_sampled.png`
(`scripts/revision/groupc_act_chart.py`).

Simulator only (64 px, small U-Net). These words are the simulator's, as the addendum defines them; they are not
readings of the real loop. Return = ΔF1 on R − 0.1 × labels / cap. 64 paired episodes per arm (seeds 2·10⁸ + e).

## Movement check first (pre-registered)

**The greedy budget policy collapses to one action on every dataset** (≥ 95 % of cycles, in fact 100 %), so by the
addendum's rule it is reported as "greedy collapses to one action", whatever its score:
- DeepCrack: always 0.5× b0, never stops → uses 50 % of the cap.
- CrackSeg9k: always 1× b0, never stops → exactly the even budget (identical to EF; difference 0 in all 64 episodes).
- OmniCrack30k: always 0.5× b0, never stops → uses 50 % of the cap.

So greedy π_B is a fixed rule, not a learned schedule. The sampled π_B spreads its choices (most common 0.5× or 1×;
stop 4–26 % of decisions) and stops early by chance in 50–98 % of episodes.

## Contrasts (mean paired difference in return, 95 % bootstrap interval)

| contrast | DeepCrack | CrackSeg9k | OmniCrack30k |
|---|---|---|---|
| G1 budget/stop: greedy − sampled (BF) | +0.013 [+0.007, +0.019] higher | +0.015 [−0.002, +0.032] no clear difference | +0.104 [+0.078, +0.131] higher |
| G2 both: greedy − sampled (BS) | +0.011 [+0.005, +0.017] higher | −0.001 [−0.018, +0.016] no clear difference | +0.051 [+0.016, +0.085] higher |
| G3 image choice: greedy − sampled (ES) | −0.004 [−0.007, −0.002] lower | −0.005 [−0.023, +0.012] no clear difference | −0.044 [−0.071, −0.018] lower |
| BF greedy − EF | +0.038 [+0.036, +0.041] higher | 0.000 (identical) | +0.061 [+0.044, +0.079] higher |
| BF sampled − EF | +0.025 [+0.020, +0.031] higher | −0.015 [−0.032, +0.002] no clear difference | −0.043 [−0.066, −0.021] lower |

Arms (mean return / F1 on R at the end / share of cap used):
- DeepCrack: EF −0.005 / 0.825 / 100 %; BF-sampled +0.021 / 0.779 / 29 %; BF-greedy +0.033 / 0.813 / 50 %.
- CrackSeg9k: EF +0.113 / 0.554 / 100 %; BF-sampled +0.098 / 0.523 / 84 %; BF-greedy = EF.
- OmniCrack30k: EF +0.143 / 0.288 / 100 %; BF-sampled +0.100 / 0.231 / 86 %; BF-greedy +0.204 / 0.299 / 50 %.

## What it says (simulator)

1. **Budget/stop: greedy is higher than sampled** on DeepCrack and OmniCrack30k, no clear difference on CrackSeg9k.
   But greedy is a fixed rule (half budget every cycle, or the even budget), not a learned schedule. Its gain over
   sampled comes from not stopping by chance and from spending half the labels.
2. **Image choice: greedy is lower than sampled** on DeepCrack and OmniCrack30k. Taking the top scores without noise
   picks similar images; the noise in sampling adds variety.
3. On OmniCrack30k the half budget ends with a higher F1 on R than the even budget (0.299 vs 0.288) with half the
   labels. Each cycle has the same number of training steps, so fewer labels means more steps per image. This is a
   simulator effect to check in the real loop; it is not expected to carry over as it is.

## What this means for part 2 (stage 3), for Kamil to decide (not changed here)

- The pre-registered part 2 arm Bg+F would run "0.5× every cycle, no stop" on DeepCrack and OmniCrack30k, and the
  plain even budget on CrackSeg9k (a repeat of E+F with other random picks).
- Options: (a) run Bg+F as written (9 runs); (b) run it only on DeepCrack and OmniCrack30k (6 runs) and report
  CrackSeg9k as "greedy = even budget"; (c) instead name it for what it is, a fixed half-budget rule, and compare it
  with E+F in stage 1 style. Any of these needs a dated addendum before stage 3.
- For the image-choice policy, keep sampling (greedy was lower or no different).
