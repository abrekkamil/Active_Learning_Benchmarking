# Cross-cluster noise check (9 Dec 2026, written before the repeats ran)

**Why.** Group A runs on two clusters: NCC (A100 MIG slices) and Hamilton8 (H200). The code uses cuDNN autotuning
(`deterministic=False`), so even same-seed runs on one GPU are not bit-identical. This check measures how much a
same-seed run moves when repeated on the same cluster and when moved to the other cluster.

**Seen before writing:** the Group A DeepCrack runs on NCC (job 1218487). I have not read their F1 beyond the smoke checks.

**Runs:** DeepCrack `random` and `fixed_rl`, seed 42, the committed Group A configs unchanged except the names and output
folder (`results/revision_noise/`):
- one more time on NCC (MIG 1g.10gb, as the originals);
- once on Hamilton8 (H200).

**Read (descriptive, no claim):**
- per arm, final test F1 and the mean test F1 over cycles 1–8 for the three runs (original, NCC repeat, Hamilton8);
- the NCC repeat − original difference (same cluster), next to the Hamilton8 − original difference (cross cluster);
- the initial set and the images picked in cycle 1, identical or not.

**Use.** The paper states the measured size. For Group B, all arms of one dataset and seed stay on one cluster either way.

## Results (read 9 Dec 2026, 15:35; descriptive, one repeat per cell)

Jobs: NCC 1218680 (random, 9.6 min), 1218681 (fixed_rl, 11.8 min); Hamilton8 19699257 (both, about 2.5 min). Reader
`scripts/revision/noise_compare.py` → `results/revision_noise/noise_check_v2.json`, chart `noise_check_v2.png`
(`noise_chart.py`). The first reader output (`noise_check.json`) had a bug in the pick check (it compared with a key the
history does not have, so it always said "different"); fixed before anything was reported. The F1 numbers are unchanged.

| arm | run | final F1 | − first run | mean F1, cycles 1–8 | − first run |
|---|---|---|---|---|---|
| random | first run (NCC) | 0.765 | | 0.673 | |
| random | repeat (NCC) | 0.730 | −0.036 | 0.718 | +0.045 |
| random | repeat (Hamilton8) | 0.764 | −0.001 | 0.679 | +0.006 |
| fixed_rl | first run (NCC) | 0.750 | | 0.667 | |
| fixed_rl | repeat (NCC) | 0.748 | −0.002 | 0.717 | +0.050 |
| fixed_rl | repeat (Hamilton8) | 0.749 | −0.001 | 0.708 | +0.041 |

- Same starting set in all 6 runs. `random` picks the same images in every cycle on both clusters, so the data path is
  identical; `fixed_rl` picks differ from cycle 1 (they depend on the trained model, which is not bit-identical).
- **The cluster adds no more variation than a plain repeat on the same cluster.** The largest final-F1 difference is
  between two NCC runs (−0.036).
- **Single cycles are unstable on both clusters:** 3 of 6 runs have a one-cycle drop to F1 0.31–0.41 (at cycles 2 or 5)
  that recovers the next cycle. These drops move the mean over cycles by up to 0.05 between plain repeats.
- Use for the paper: report that mixing clusters is within run-to-run noise; read differences between arms only over
  seeds; with 3 seeds, final-F1 differences below about 0.04 cannot be told from run-to-run noise on this evidence.
  The one-cycle drops are worth a look before Group B (one checkpoint per cycle, `ckpt_rule: last`).
