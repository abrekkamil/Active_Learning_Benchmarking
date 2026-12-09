# Diagnosis: one-cycle F1 drops (9 Dec 2026, 15:55). Exploratory, changes nothing in Group A

**Seen before writing this.** The noise check (`2026-12-09_noise_check.md`) and the Group A runs read so far: on
DeepCrack, 5 of 10 runs have one cycle where test F1 falls by more than 0.15 below both neighbours (to 0.31–0.44)
and recovers the next cycle. R (val) F1 falls in the same cycle, so the end-of-cycle model really is worse.
Recall swings both ways (0.84 in one drop, 0.19–0.28 in others); training loss stays smooth. OmniCrack30k and
CrackSeg9k swing by about 0.1 between cycles. Training: U-Net with BatchNorm, Adam at constant lr 1e-3, batch 8,
`drop_last=False`, 90 steps per cycle, the reported model = the weights after the last step (`ckpt_rule: last`).

**Question.** Is the model at the last step of a cycle a noisy point on a trajectory that is otherwise fine?
If so, is it the weights (constant learning rate) or the BatchNorm running statistics?

**Run.** DeepCrack `random`, seed 42, same config as Group A, 3 repeats on Hamilton8 (one job each, 15 min, 1 GPU).
`random` picks the same images in every repeat, so the labelled sets are identical. Script
`scripts/revision/diag_drops.py` subclasses the normal system and only adds measurements; the RNG state is saved
and restored around every measurement, so training and picks follow the normal path. At each cycle it records:
1. R F1 and test F1 after each of the last 10 steps (the last one is the reported model);
2. test and R F1 of an exponential moving average of the weights and BatchNorm buffers (decay 0.9, updated every step);
3. test and R F1 of the reported weights with BatchNorm statistics re-estimated on the labelled set;
4. the labelled-set size and the size of the last batch of an epoch.

**How I will read it (descriptive).**
- If test F1 over the last 10 steps of a cycle spans more than 0.2 in some cycles: the last-step model is a
  noisy draw → "last step is fragile".
- If the moving average does not show drops where the reported model does: the weights' noise is the cause, and a
  fix is averaging or decaying the learning rate at the end of each cycle.
- If re-estimating BatchNorm statistics removes the drops: the running statistics are the cause.
- Any fix for Group B goes in a dated addendum before Group B runs; Group A stays as run.

Output: `results/revision_diag/` (NCC, fetched add-only from Hamilton8).
