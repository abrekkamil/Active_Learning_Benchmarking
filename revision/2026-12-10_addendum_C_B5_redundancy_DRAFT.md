# Addendum C (DRAFT): B5 · controlled redundancy (R1.7, R2.2)

Drafted 10 Dec 2026 ~17:45. **Status: DRAFT, not approved, nothing built or run.** It becomes binding only after Kamil
approves it and it is committed before any B5 data are made or any B5 job runs. It adds stage B5 to the Group B
pre-registration (`2026-12-10_preregistration_groupB.md`, 37a402a; B2 + B4 approval 5a794d0) and changes nothing
else in it.

**What had been seen when this was drafted:**
- Group A (1 seed, descriptive; `2026-12-09_groupA_read.md`): no ranking of the arms on any dataset.
- The BatchNorm-fix smoke (DeepCrack seed 42; `2026-12-10_bnsmoke_read.md`).
- B1–B4 are submitted on Hamilton8, but none has started. No Group B result exists.
- The CrackSeg9k photo-split record (`~/Datasets/crackseg9k_photosplit_20261209/split.csv`). Its pool has
  7,224 images from 1,289 photo groups, so there are about 5.6 crops per photo. Crops per photo by source: Rissbilder
  2,166 from 140 photos, Crack500 2,464 from 351, CFD/Ceramic/CrackTree200 one each.
- No redundancy index has been computed on any dataset.

## 1. What the reviewers asked

- **R1.7:** "Treat redundancy as a hypothesis unless isolated."
- **R2.2:** the takeaway "savings scale with redundancy" is already known (e.g. Mittal et al. 2025). The response
  plan promised "a controlled redundancy experiment with a pre-labelling redundancy index".

So B5 must:
1. vary redundancy alone, with everything else fixed;
2. measure, label-free, how redundant a pool is before anyone labels it.

## 2. Design in one paragraph

Take one crop per photo from the CrackSeg9k photo-split pool, so the base set has little natural redundancy.
Build four pools of the **same size** (1,288 images). At level m, the pool holds 1,288/m distinct images
("originals") plus m − 1 near-copies of each:

| level | m | originals | near-copies | share of the pool that is a copy |
|---|---|---|---|---|
| L1 | 1 | 1,288 | 0 | 0 % |
| L2 | 2 | 644 | 644 | 50 % |
| L4 | 4 | 322 | 966 | 75 % |
| L8 | 8 | 161 | 1,127 | 87.5 % |

Pool size, label budget, training steps, R and test are identical at every level. Only the redundancy changes.
Every AL arm and random run at every level; the question is whether the AL arms' advantage over random grows with m.

## 3. The pools

**Base set.**
- From each of the pool's 1,289 photo groups, take one image (uniform within the group, seed 20261210).
- Drop one at random so the count, 1,288, divides by 8.
- R (103) and test (1,832) are the photo split's, unchanged. No photo group crosses parts (addendum A).

**Originals, nested.**
- Order the 1,288 base images by a seeded random permutation, stratified by source so every prefix keeps the
  source mix.
- The originals at level m are the first 1,288/m of that order. So L8's 161 ⊂ L4's 322 ⊂ L2's 644 ⊂ L1's 1,288.

**Near-copies.**
- Each original u has a fixed sequence of 7 copies; level m uses the first m − 1. The copies are nested too.
- Copy j of u is made with its own random generator, seeded from (20261210, u, j):
  - a random crop with side 80–95 % of the original, at a random position, resized back to the original size
    (image bilinear, mask nearest-neighbour, mask kept binary);
  - a horizontal flip with probability 0.5;
  - brightness and contrast factors drawn from 0.9–1.1;
  - JPEG re-encoding at quality 85–95, then saved as PNG.
- Image and mask always get the same geometric change. This mimics overlapping crops of one photo, which is how
  redundancy arises in CrackSeg9k (5.6 crops per photo) without changing the source mix.
- Training uses no augmentation in this loader, so a copy is new pixels to the model, as a real overlapping crop is.

**Files.**
- On NCC: `~/Datasets/crackseg9k_redund_20261210_m{1,2,4,8}/` with `train/` (the pool, real files), plus `val/`
  and `test/` as symlinks to the photo split. `manifest.csv` per level: file, original id, copy index (0 =
  original), source, photo group.
- Built by `scripts/revision/make_cs_redundancy.py` in a Slurm CPU job, not on the login node. Copied to Hamilton8 under
  `/nobackup/vzcl68/alb/Datasets/`.
- Checked by `scripts/revision/tests/test_redundancy.py`:
  - sizes;
  - nesting;
  - the source mix of each level within 1 image per source of the base share;
  - every copy's mask is the original's mask under the same transform;
  - reruns give identical bytes;
  - R, test and pool share no photo group.

## 4. Pre-labelling redundancy index

Two numbers, computed from the images only. No labels and no trained crack model are used.

- **I_nn (primary):** the mean, over pool images, of the cosine similarity to the most similar other pool image.
  Features are ImageNet ResNet-18 global-average-pooled features (torchvision weights, cached on both clusters) at
  224 px. 0 means nothing alike; 1 means exact copies.
- **I_ph (secondary):** the share of pool images that have another pool image within pHash Hamming distance 8. This
  is addendum A's near-duplicate threshold.

Computed by `scripts/revision/redundancy_index.py` (CPU job) on:
1. the four B5 pools;
2. the real pools: DeepCrack (250), CrackSeg9k photo split (7,224) and OmniCrack30k dedup (13,963), plus the
   1,288-image base set.

**Index check (pre-registered):** I_nn must rise strictly from L1 to L2, L4 and L8. If it does not, the index is
reported as failed and not used to describe the real datasets.

The real datasets' index values are descriptive. With three datasets, no claim about "savings scale with
redundancy across datasets" will be made from them. They only place each real dataset on the same scale as the
controlled levels.

## 5. Arms, runs, settings

**Arms:**
- `random`: the reference;
- `entropy`;
- `fixed_rl`;
- `coreset` (B3's k-centre greedy);
- `full`: all 1,288 pool images, descriptive.

`dyn_rl` and `sched` are left out, because their budget stays even (B1's P3/P5 test that). `rand_filt` is left out
to keep the design small (see Q3).

**Settings:**
- As B1 for CrackSeg9k-pg: U-Net, 256 px, `bn_recompute`, per-image test counts, R = 103, oracle epochs 5,
  `simple_diversity` initial set.
- Initial 5 % and query 2 % of the pool, 8 cycles. That is 64 + 8 × 25 = 264 pool labels (+ R 103) at every level.
- Steps by Group A's rule for a 1,288 pool: warm-up 24, then 230 per cycle. `full` gets 50 epochs as in Group A (8,050 steps).
- `save_cycle_ckpts` off.

**What this budget means:** 264 labels against 1,288, 644, 322 and 161 originals. A uniform random pick of 264 from
the pool covers on average about 264, 237, 193 and 135 distinct originals. So random's waste on copies grows from
0 to about half its labels.

**Runs:** 4 levels × 4 AL arms × 3 seeds (42, 123, 2026) = 48 AL runs + 12 `full` = 60 runs.

**Jobs:** one per level × seed (12 jobs), via `run_B_ham.sbatch` with stage `B5` (prefix `rvB5`), so all arms of a
level × seed run on one cluster (V8).

## 6. Compute

- Each AL run has about 18 % of a B1 CrackSeg9k run's training steps on a pool 18 % the size. Test scoring per cycle
  is the same (1,832 images).
- Estimate: ≈ 0.1 H200-h per AL run and ≈ 0.1 per `full`, so **≈ 6 H200-h in total** (12 jobs of ≈ 0.5 h; 1.5 h
  limit each).
- Making the pools and the index: CPU only, ≈ 1 h of one CPU job. Disk: ≈ 4,000 new PNGs, < 1 GB.
- B5 queues behind B1–B4 on Hamilton8, or runs on NCC if a GPU frees first (`save_cycle_ckpts` is off, so the
  NCC home has room).

## 7. Validity checks

These are `check_runs.py --group B --stage B5`, with V1–V8 as in the pre-registration, plus:
- **V5:** R = 103, and the pool size is 1,288 at every level.
- **V9:** the run's data folder matches the level in its name, and its `manifest.csv` md5 matches the one recorded
  when the pools were built.
- **V1:** within a level × seed, every AL arm starts from the same initial set (the initial set may differ between
  levels, because the pools differ).

## 8. Reading rule

**Primary measure:** final test F1 (end of cycle 8), as in B1. The words "higher", "lower" and "no clear
difference" are as in the pre-registration, section 8: all 3 seeds agree **and** the 95 % bootstrap interval excludes 0
(1,000 resamples of test images, the same resample for every run, F1 from pooled per-image counts, averaged over
seeds).

| # | contrast | question |
|---|---|---|
| **C1 (main)** | [A − random] at L8 − [A − random] at L1, for A = entropy, fixed_rl, coreset | does the AL advantage grow when the pool is redundant? |
| C2 | random at L8 − random at L1 | does redundancy cost random sampling? (expected "lower") |
| C3 | A − random at each level (12 contrasts) | where does each arm beat random? |

**Decision for the paper:**
- If C1 is "higher" for an arm, the paper may say that arm's gain over random grows with redundancy *in a controlled
  test*.
- If C1 is "no clear difference" or "lower", the paper says the redundancy explanation is **not supported** for that
  arm, and the old sentence ("savings scale with redundancy") is removed or marked as a hypothesis (R1.7).
- No correction for multiple contrasts; every row is reported.

**Secondary (descriptive):**
- C1 and C2 at L2 and L4 (the trend over all four levels, plotted against m and against I_nn);
- mean test F1 over cycles 1–8;
- **coverage:** distinct originals among the labelled pool images, per cycle (from `selected_samples` names and the
  manifest), against random's expected value;
- `full` per level;
- the index on the real datasets.

**Expectations, written before any run (not hypotheses to test):**
- coreset should gain most from redundancy, because near-copies sit close in feature space;
- entropy and fixed_rl (which picks within the entropy top 40 %) may pick several copies of the same hard image, so
  their coverage could be below random's.

## 9. Code needed before launch

1. `make_cs_redundancy.py` + `test_redundancy.py` (section 3).
2. `redundancy_index.py` (section 4).
3. `make_configs_B.py`: stage B5 (60 configs, `config/revision_B/B5/`).
4. `run_B_ham.sbatch` / `submit_B_ham.sh`: stage B5, plan `B5` (12 jobs, 1.5 h). Map the new data folders to
   Hamilton8.
5. `check_runs.py --stage B5`: V5 pool 1,288, V9.
6. Reader: coverage from `selected_samples` + manifest.
7. One GPU smoke (L8, seed 42, random + coreset, 2 cycles × 5 steps, ≤ 15 min) before the 12 jobs.

## 10. Open questions for Kamil

- **Q1 · base pool.** The deduplicated base (one crop per photo, 1,288 images) is clean but small. The alternative
  is a larger base with CrackSeg9k's natural redundancy left in (e.g. 7,200 images, whose L1 is already about 5.6 crops
  per photo). That base is muddier and about 5× the compute. My recommendation: the deduplicated base.
- **Q2 · natural copies too?** An extra, descriptive arm could use real crops of the same photo instead of synthetic
  copies, for the levels the photo groups allow. It is closer to real data, but the source mix would then change with
  the level. My recommendation: synthetic only, and say so in the paper.
- **Q3 · arms.** Add `rand_filt` (+12 runs, ≈ +1 H200-h) so the RL arm's redundancy effect can be split into
  "the entropy filter" and "the learned pick"? My recommendation: yes, it is cheap.
- **Q4 · compute.** ≈ 6 H200-h (≈ 7 with `rand_filt`), 12 Hamilton8 jobs, after a ≤ 15 min smoke.
