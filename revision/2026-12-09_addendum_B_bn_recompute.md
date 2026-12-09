# Addendum B · recompute BatchNorm statistics at the end of each cycle · 9 Dec 2026

Protocol change for **Group B onwards**. Group A stays as run and is not re-read.
Written after reading Group A (`2026-12-09_groupA_read.md`), the noise check
(`2026-12-09_noise_check.md`) and the drops diagnosis (`2026-12-09_drops_diagnosis.md`).
Nothing of Group B has run. Kamil approved the change on 9 Dec (~19:35).

## Why

The drops diagnosis showed that the one-cycle collapses (test F1 down to 0.06) come from the
BatchNorm running statistics, which lag behind the weights. Recomputing them on the labelled
set removed every drop (lowest cycle 0.68 vs 0.06) and cut the spread of final F1 over three
identical repeats from 0.139 to 0.040. Without the fix, one seed's final F1 is mostly noise,
and the RL reward (change in R F1) is noisy for the same reason.

## What changes

- New config key `bn_recompute` (default `false`, so every earlier config behaves as before).
  All Group B configs set `bn_recompute: true`, for every arm.
- Where: at the end of `train_steps` (`src/revision_protocol.py`), which every arm uses for
  the warm-up and for each cycle, including `full`. So R scores, the RL reward, the test
  curve, the reported final model, saved checkpoints and the next cycle's selection all use
  the recomputed statistics.
- How: `torch.optim.swa_utils.update_bn` on the same labelled set used for training,
  batch size as in training, no shuffling, cumulative average (statistics reset first).
  This is what the diagnosis did.
- Random-number states (Python, NumPy, torch CPU and CUDA) are saved before and restored
  after the recompute. Training forward passes use batch statistics, so the weights, the
  shuffles and the image picks are the same as without the fix; only the stored
  statistics differ.
- Time spent is logged per cycle (`bn_recompute_time`).

## What does not change

- Steps, learning rate, batch size, arms, budgets, R, test set, `ckpt_rule: last`.
- The RL arms' oracle model (trained once, frozen, used only for state features) is not touched.
- Models without BatchNorm (GroupNorm option) are unaffected: the call does nothing.
- dyn_rl stays as in the paper (decision in `2026-12-09_dynrl_budget_check.md`).

## Smoke check before Group B (descriptive, not a comparison)

Hamilton8, 1 H200, ≤ 15 min each: DeepCrack seed 42, `random` and `fixed_rl`, with
`bn_recompute: true` → `results/revision_bnsmoke/`. Pass if:
1. the runs finish and `bn_recompute_time` is logged for every cycle;
2. `random` picks the same images per cycle as Group A's `random` run;
3. no cycle's test F1 falls below 0.5 (descriptive; the diagnosis's lowest was 0.68);
4. `random`'s per-cycle test F1 is close to the diagnosis's recomputed-statistics values for
   the same seed (within the 0.04 repeat spread; GPU runs are not bit-identical).
If any fails, diagnose from the log before any Group B run.
