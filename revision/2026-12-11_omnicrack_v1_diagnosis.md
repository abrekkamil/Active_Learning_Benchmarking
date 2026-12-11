# Group B, B1 OmniCrack30k seed 42: why two arms started from a different first set (11 Dec 2026, 03:28)

Written after the check failed and before any Group B result was read. The arms' scores were not looked at.

## What failed

`check_runs.py --group B` on B1 OmniCrack30k s42 (Hamilton8 job 19706841, all 7 arms in one job on gn1):
V1 "every AL arm starts from the same first labelled set" fails. dyn_rl and rand_filt started from a set
that differs in 5 of 698 images from random, entropy, fixed_rl and sched (the same 5 in both). Those four
match Group A's seven OmniCrack runs exactly. DeepCrack and CrackSeg9k s42 pass V1.

## Cause (proven)

The first set comes from `simple_diversity`: per-image pixel statistics (13,963 × 512, float32), then
`KMeans(n_clusters=698, random_state=42)` and the image closest to each centre. KMeans in scikit-learn
runs multi-threaded (OpenMP + OpenBLAS); its sums are not bit-identical from one process to the next.
On these data that is enough to send it into one of two clusterings.

Evidence (all CPU, Hamilton8 test node cn120, scikit-learn 1.7.2; files in
`results/revision_B_diag/coldstart_omnicrack_s42_20261211/`):

1. Inputs are identical in every arm. The loader has no randomness; every image comes from the 256 px cache
   (unchanged since 9 Dec). A missing cache file could not fall back silently: the fallback paths in the
   Hamilton8 manifest are NCC paths and do not exist there, so the run would have crashed.
2. The features were computed once (job 19709352) and KMeans was rerun in 38 fresh processes
   (jobs 19709352, 19709370): **31 gave the majority set, 7 gave exactly the dyn_rl/rand_filt set.**
   Final inertia varies by process (6975.89 for the second clustering, 6976.17–6976.19 for the first),
   including with 1 or 4 OpenMP threads.
3. The swapped images are not near-ties in a stable clustering (0.003–0.2 further from their centre;
   two of them in the same cluster), which also points to a different clustering, not to a last-step tie
   (job 19709369).

So about one run in five on OmniCrack30k draws the other first set. Nothing is wrong with the data or the arms'
code. The same can happen on any dataset and seed; it did not happen on DeepCrack or CrackSeg9k s42.

## Consequences

- The two OmniCrack s42 runs (dyn_rl, rand_filt) are not read (pre-registration: "a run that fails is
  reported and rerun, not read").
- Seeds 123 and 2026 (not started) carry the same risk for every dataset: with 6 arms each computing
  the set on its own, a V1 failure on OmniCrack is more likely than not.
- Group A was not affected (all its V1 checks passed).

## Proposed fix (needs Kamil's approval and a dated addendum before the next B1 job starts, 11 Dec ~15:28)

Compute the first set once per dataset × seed and have every arm use that file. The method is unchanged:
it is the same `simple_diversity` set, only made once. Then rerun OmniCrack s42 dyn_rl and rand_filt with the
set the other four arms used (2 runs, ≈ 40 min on one H200).
