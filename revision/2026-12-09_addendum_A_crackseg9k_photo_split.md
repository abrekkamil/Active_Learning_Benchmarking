# Addendum A to the Group A pre-registration: CrackSeg9k photo-grouped split (written 9 Dec 2026, 12:55)

**Why.** The near-duplicate audit (`results/revision_audit/crackseg9k_neardup_20261209/summary.md`, job 1218542) found that
1,528 of 1,827 official CrackSeg9k test images (84 %) are crops of a photo that also gave train crops. It also found 61
exact pixel copies between train and test. Scores on the official split are inflated, which is exactly R1.1 and R1.2.
Kamil decided (12:45): redo the CrackSeg9k split now.

**What had been seen when this was written:**
- The audit above.
- Three CrackSeg9k Group A arms (dyn_rl, fixed_rl, entropy) had started on the official split and were cancelled at about
  12:50. Their logs show test F1 at cycles 0–1 (for entropy: 0.013, then 0.107). Those runs are not read and not
  reported; their files stay where they are.
- DeepCrack and OmniCrack30k Group A are unchanged by this addendum. DeepCrack is running.

## New split (replaces "CrackSeg9k: official test" in section 2)

1. **Groups.** Two images are in the same group if any of these holds (union-find):
   - (a) same source and same photo id, parsed from the original file name as in the audit;
   - (b) identical pixels;
   - (c) pHash distance ≤ 8 and mean grey difference ≤ 12 (64 × 64). This is wider than the audit's reporting rule, so
     it also catches the shifted crops the audit sheets showed.

   A group's source is its most common source.
2. **Test.** Per source, shuffle the groups (seed 20261209). Move whole groups to test until the source's test count
   reaches its official test count. The group that crosses the line is included, so per-source test sizes stay about as
   in the paper (total about 1,827).
3. **R.** From the remaining groups, shuffle (seed 12345). Take whole groups until R has at least 100 images. The actual
   size is recorded.
4. **Pool** = everything else. No group spans two of pool, R and test.
5. **Kept:** every image, including exact copies; they now sit on one side only.
6. **Checks before any run:**
   - no group in two parts;
   - per-source counts per part;
   - pairs with pHash ≤ 10 across parts, listed as a residual.

## What changes in the runs

- New dataset key `crackseg9k_pg`, with files in `~/Datasets/crackseg9k_photosplit_20261209/{train,val,test}` (symlinks to
  the original files) and loader option `val_source: dir`.
- Experiment names `rv_crackseg9k_pg_<arm>_s42`.
- The initial set, budgets and steps are recomputed from the new pool size by the same rules as section 3 (5 % initial,
  2 % per cycle, 10 epochs of the mean labelled size per cycle, warm-up 3 epochs).
- Arms, protocol and reading rule are unchanged.
- The paper reports the photo-grouped CrackSeg9k numbers. The official split is mentioned only as the reason for the change.
