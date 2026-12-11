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
