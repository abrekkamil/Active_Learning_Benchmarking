# Group C addendum A: simulator details (11 Dec 2026 ~10:55, before any simulator run)

**What had been seen:** nothing of Group C except a 2-cycle CPU check of the stage 1 code (DeepCrack front-loaded,
3 steps per cycle, job 1222548: checks the schedule and the shared first set, not read for any result). No simulator
code had run.

The pre-registration (`2026-12-11_preregistration_groupC.md`, section 1) leaves the simulator's numbers to the smoke
test. While writing the code, three points of its text could not work as written. They are fixed here, before any run.

## A1. Image-choice state (π_S)

The pre-registration says π_S uses "the existing RL state of each image". That state is the frozen oracle's 1,024
bottleneck features plus 3 uncertainty numbers. The oracle features of a 64-px simulator model and of the 256-px real
oracle are not the same features, so a policy trained on one cannot be used on the other.

**Changed to** 5 numbers per image, each z-scored within the current shortlist (so their scale does not depend on the
image size or the model):
1. entropy, 2. 1 − confidence, 3. 1 − margin (the 3 uncertainty numbers of the existing state, current model);
4. predicted crack fraction (current model);
5. novelty = 1 − the largest cosine similarity between the image's pooled bottleneck features and those of the
   labelled images (current model).

The same function computes them in the simulator and, in stage 3, in the real runs.

## A2. Shortlist in the simulator

There is no separate oracle model in the simulator. The shortlist is the 40 % of the sub-pool with the highest entropy
under the current simulator model. In stage 3 the shortlist stays as in Group B (the frozen oracle's entropy).

## A3. Simulator model and data

- The real U-Net (31 M parameters) is too slow on CPU for about 1,280 episodes per dataset. The simulator uses the same
  U-Net layout (4 down, 4 up, BatchNorm, cross-entropy, Adam lr 1e-3, batch 8) with a quarter of the channels
  (16-32-64-128-256).
- Images: the real runs' 256-px tensors, average-pooled to 64 px. Masks: max-pooled to 64 px, so that thin cracks
  are kept (`scripts/revision/groupc_cache.py`). The pool and R are the real runs' (same loaders and configs); the test
  set is never loaded.
- Each episode: a random sub-pool of min(2,000, pool) images; the first labelled set (random) and b0 take the real
  runs' fractions of the pool (DeepCrack 45 of 250 and 6; CrackSeg9k 361 of 7,224 and 144; OmniCrack30k 698 of
  13,963 and 279), scaled to the sub-pool size.
- BatchNorm statistics are recomputed on the labelled set after each cycle's training (as in Group B).
- Warm-up and steps per cycle: set by the smoke test (stage 2 step 1), before any policy-training run, and written in
  the smoke-test note.

## A4. Training details fixed now

- REINFORCE with reward-to-go per cycle and a moving-average baseline per cycle index (rate 0.1).
- π_B: MLP 8 → 32 → 32 → 5, entropy bonus 0.01. π_S: MLP 5 → 32 → 32 → 1 score per image; k images are drawn by
  Gumbel top-k and their Plackett-Luce log-probability is used. Adam lr 3e-3 for both.
- Updates and episodes: 20 updates × 64 episodes per dataset (as in the pre-registration).
- The policies saved after the last update are the ones used in stage 3 (no picking of a "best" update).

## Time-stamp correction (10:58)

The pre-registration's header times ("approved ~10:58", "pre-registered ~11:00") were guessed, not read from the clock.
The record is git: Kamil's approval came at about 10:42, and the pre-registration was committed at 10:46 (af157fd),
before any Group C job.
