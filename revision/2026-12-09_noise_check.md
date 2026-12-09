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
