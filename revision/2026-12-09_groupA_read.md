# Group A read (9 Dec 2026, 18:55). Descriptive only: one seed, as pre-registered

Pre-registration `2026-12-09_preregistration_groupA.md`; addendum A (CrackSeg9k photo split). Reader
`scripts/revision/groupA_read.py` → `results/revision_groupA_read/groupA.json`, chart `groupA_curves.png`.

**Where each ran.** DeepCrack: NCC (1218487). CrackSeg9k photo split: Hamilton8 (19698644–49). OmniCrack30k: NCC
(1218501, 03, 05, 07: dyn_rl + sched, fixed_rl, entropy, random), Hamilton8 (19699193–94: rand_filt, full). All
COMPLETED. The cancelled official-split CrackSeg9k runs (1218488–99) are not read. Results from Hamilton8 fetched
add-only to `results/revision_2026-12_ham/`.

**Validity.** `check_runs.py` V1–V5 pass on all three datasets (same starting set per dataset, same number of
main-model updates per arm, 9 test-curve points, final labelled counts as planned, R = 50 / 103 / 100). OmniCrack30k
arms on the two clusters agree on V1, V2 and V5.

**Final test F1 (one seed).**

| arm | DeepCrack | CrackSeg9k (photo split) | OmniCrack30k |
|---|---|---|---|
| dyn_rl | 0.751 | 0.592 | 0.358 |
| fixed_rl | 0.750 | 0.612 | 0.460 |
| sched | 0.732 | 0.557 | 0.446 |
| entropy | 0.707 | 0.551 | 0.446 |
| random | 0.765 | 0.577 | 0.400 |
| rand_filt | 0.688 | 0.616 | 0.374 |
| all labels (same number of steps) | 0.728 | 0.508 | 0.405 |

**What can be said.**
- No ranking. On DeepCrack, three repeats of one arm with the same images gave final F1 0.62–0.76
  (`2026-12-09_drops_diagnosis.md`); every spread between arms above is within about that size.
- The one-cycle drops are visible here too (DeepCrack cycles 4–5; OmniCrack30k fixed_rl cycle 7, sched cycle 5).
  Their cause is the BatchNorm running statistics (diagnosis note).
- `dyn_rl` split its budget evenly in every cycle on all three datasets (DeepCrack 6 each; CrackSeg9k 147–148;
  OmniCrack30k 283), so `sched` replayed an even schedule and the "dynamic budget" did nothing in Group A. Why is
  still open (to check before Group B).
- "All labels" with the same number of optimiser steps is not above the active-learning arms (below most on
  CrackSeg9k). With fixed steps it sees each image fewer times, so in this protocol it is a same-compute reference,
  not an upper bound. The paper must say so.

## Correction (10 Dec 2026, 20:42 by the commit time; first written as "23:45" by a wrong clock guess; written after Group A and the first Group B DeepCrack seed were read, before any Group B reading)

The row label "all labels (same number of steps)" and the bullet calling it a same-compute reference are **wrong**. As the
pre-registration (section 4) says, `full` trains for 100 epochs (DeepCrack) or 50 epochs (CrackSeg9k, OmniCrack30k) of the
pool, as in the paper. Logged updates: DeepCrack 3,200 vs 738 for every AL arm; CrackSeg9k 45,150 vs 10,298; OmniCrack30k
87,300 vs 19,864 (about 4.3–4.4×). So "all labels" got more optimiser steps than the AL arms, not the same, and it still
scored below most of them in Group A (one seed). Read the row as "all labels (the paper's full-supervision schedule)". Why
it scores lower is not diagnosed (BatchNorm was not recomputed in Group A; Group B's `full` has the fix). The numbers above
are unchanged.
