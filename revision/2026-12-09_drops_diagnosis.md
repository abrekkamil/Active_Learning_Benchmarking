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

## Results (read 9 Dec 2026, 18:15; exploratory)

Jobs Hamilton8 19701911–13 (10, 10, 6 min). Output `results/revision_diag/diag_*.json`, logs `dg_r*_*.out`, chart
`diag_drops.png` (`scripts/revision/diag_chart.py`). The images picked were the same as the Group A run in every cycle
of all 3 repeats, so the measurements did not change the path.

| cycles 1–8, 3 repeats (24 points) | mean test F1 | lowest | spread (sd) | final F1 of the 3 repeats | mean R F1 | sd on R |
|---|---|---|---|---|---|---|
| as reported now (weights after the last step) | 0.651 | 0.064 | 0.169 | 0.760, 0.709, 0.622 | 0.699 | 0.187 |
| moving average of weights + BatchNorm buffers | 0.709 | 0.594 | 0.042 | 0.720, 0.705, 0.696 | 0.767 | 0.026 |
| same weights, BatchNorm statistics recomputed on the labelled set | 0.734 | 0.682 | 0.025 | 0.741, 0.750, 0.710 | 0.777 | 0.018 |

- **The last-step model is fragile.** Within the last 10 steps of a cycle, test F1 spans 0.09 (median) and more than
  0.2 in 3 of 24 cycles. Worst: repeat 1, cycle 4: 0.75 at step 87, 0.25 at step 89, 0.06 at step 90.
- **The cause is the BatchNorm running statistics, not the weights.** The same weights with statistics recomputed
  on the labelled set (one pass, no gradient) give 0.69 at that point, and no cycle falls below 0.68. In train mode
  BatchNorm uses each batch's own statistics, so the training loss looks fine; at evaluation it uses running averages
  that lag behind weights moving at Adam lr 1e-3. R shows the same (sd 0.187 → 0.018).
- Short last batches (`drop_last=False`) are not the main trigger: the worst fall came on full batches. A batch of one
  image two steps before the end may add a smaller fall (cycle 2: 0.74 → 0.57–0.62 in two repeats); not tested.
- **Run-to-run spread of the final F1 falls from 0.139 to 0.040** with recomputed statistics, so Group B arms would
  be far easier to tell apart.
- Limits: DeepCrack only (45–93 labelled images), `random` only, one seed, 3 repeats. OmniCrack30k and CrackSeg9k swing
  by about 0.1 between cycles; not tested whether it is the same cause.

**Proposal for Group B (Kamil decides; needs a dated addendum before Group B runs).** At the end of each cycle,
recompute the BatchNorm statistics on that cycle's labelled set before R or test sees the model. It uses only
images the method already has, adds one forward pass, and is the same for every arm. Check it first in Group B's
smoke test on all three datasets. Group A stays as run and is reported as run.
