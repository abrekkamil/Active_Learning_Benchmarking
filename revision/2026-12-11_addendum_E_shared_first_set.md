# Addendum E to the Group B pre-registration: one shared first labelled set (11 Dec 2026, 04:08)

Approved by Kamil on 11 Dec 2026 (~04:00, "Yes do that"). Written before any code change and before any Group B
result has been read.

**What had been seen when this was written:** only the validity checks of B1 seed 42 (all three datasets) and
B3 seed 42. The OmniCrack30k B1 check V1 failed for dyn_rl and rand_filt. No arm's scores have been compared or
read. Diagnosis: `revision/2026-12-11_omnicrack_v1_diagnosis.md` (KMeans in the `simple_diversity` cold start is
not bit-exact between processes; on identical features 31 of 38 fresh runs gave one set, 7 another).

## Change

1. For the `simple_diversity` cold start, the first labelled set is computed **once per training pool** and
   stored; every later run with the same pool, size and seed loads it instead of recomputing it.
   - Key: dataset type, seed, number of images, and a hash of the training pool's file names (so runs whose
     pools differ, such as B2 with its reserved R, never share a file).
   - Stored in `results/revision_B/initial_sets/<key>.json` (on Hamilton8), written atomically; if two runs compute
     it at the same time, the file written first wins and both use it.
   - Each run records in its history where its set came from (`initial_set_source`: computed or loaded, and the file).
   - The method is unchanged: the same `simple_diversity` set, made once instead of once per arm. Loading it does not
     touch any random number generator, so everything after the first set runs exactly as before.
   - Other cold starts (`random`, used by the `full` arm) are unchanged.
2. Config key `initial_set_dir` (empty = old behaviour). Added to every Group B config that has not run yet,
   and to the two reruns below. Runs already finished keep their configs.
3. Seed-42 files are written from runs that already passed V1, before any further run:
   - DeepCrack and CrackSeg9k-pg: the set all their B1 arms used (so B2/B4/B5 runs with the same pool reuse it);
   - OmniCrack30k: the set used by random, entropy, fixed_rl and sched (and by all of Group A).
4. **Reruns:** B1 OmniCrack30k s42 dyn_rl and rand_filt, with that set (one Hamilton8 job, 1 H200, ≈ 40 min).
   The failed runs are kept (moved aside, never read) for the record. sched is not rerun: it copied dyn_rl's
   budgets, and with dyn_rl's budget split even on every cycle in Group A and the BN-fix smoke, the rerun's budgets are
   checked against the old ones; if they differ, sched is rerun too (≈ 20 min more) before reading.

## Checks

- V1 must pass on every dataset × seed (it now holds by construction, and the check still runs).
- Before submitting: a CPU test shows that a run with `initial_set_dir` gives bit-identical results to a run
  without it when both get the same set, and that a second run loads the file instead of recomputing.

## Not changed

Arms, steps, budgets, R, seeds, the reading rules of the pre-registration, and every result already produced.
