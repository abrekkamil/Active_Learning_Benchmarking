# Addendum D: B6 · per-image F1, thin cracks, annotation-cost proxy (R1.7, R2.3)

Drafted 10 Dec 2026 ~18:40; **approved by Kamil 10 Dec ~18:50** ("Yes, as recommended": Q1–Q4 as recommended).
Committed before any B6 script exists or reads a B1 or B3 checkpoint or result. The text is the draft's
(`2026-12-10_addendum_D_B6_perimage_thin_cost_DRAFT.md`, 9948c2e) with only this header, the model file in section 2
and section 9 answered. It adds stage B6 to the
Group B pre-registration (`2026-12-10_preregistration_groupB.md`, 37a402a) and changes nothing else in it.

**What had been seen when this was drafted:**
- No B1, B3 or B5 result exists; all Group B jobs are pending on Hamilton8.
- Group A (1 seed, descriptive): no ranking.
- The BatchNorm-fix smoke runs (DeepCrack seed 42: random, fixed_rl, coreset; `2026-12-10_bnsmoke_read.md`). Their
  logs show per-image [tp, fp, fn] for all 237 DeepCrack test images; none has an empty ground truth. Their final
  checkpoints (`last.pth`) are on Hamilton8.
- The B5 redundancy index (addendum C). It is not used here.
- How the code logs picks: `selected_samples` holds loader indices ("train_182"), not file names. Checkpoints
  `cycleNN.pth` are saved after the test-curve evaluation of that cycle, so they hold exactly the weights that
  produced the logged per-image counts.

## 1. What the reviewers asked

- **R1.7:** "Add per-image distributions and thin-crack sensitivity. Separate numerical maxima from reproducible
  superiority. Separate labelled-image counts from annotation effort."
- **R2.3:** selection ignores defect characteristics and inspection workflows: topology, cost, noise (Guo et al.
  2023; Pantoja-Rosero et al. 2024).

B6 adds three readings, each with no new training:
1. per-image F1;
2. thin-crack sensitivity;
3. an annotation-cost proxy.

"Reproducible superiority" is already handled by B1's three seeds and its reading rule.

## 2. Runs it reads

- **B1 and B3:** 3 datasets × 3 seeds × 8 arms (dyn_rl, sched, fixed_rl, rand_filt, entropy, random, coreset, full)
  = 72 runs.
- **Model:** the final model of each run: `last.pth`, saved once after the last cycle (`ckpt_rule: last`). It is
  the same model as the last `cycleNN.pth`; W1 and W2 check this. Per-cycle values are read
  from the logs where no inference is needed.
- **Descriptive only:** B2, B4 and B5 saved no checkpoints. For them only parts 3 and 5 below (from logs) are
  reported.

## 3. Per-image F1 (logs only, no GPU)

From the logged per-image counts at every cycle (`test_curve_per_image`):

- **Per-image F1** = 2tp / (2tp + fp + fn), for test images whose ground truth has a crack (tp + fn > 0).
- **Images with no crack** (tp + fn = 0) are counted apart. False alarm = at least 1 predicted crack pixel. Their share
  and their median false-pixel count are reported.
- **Per arm and dataset:**
  - median and interquartile range of per-image F1;
  - share of images with F1 < 0.1 ("missed");
  - distribution plots (final model, 3 seeds pooled).
- **Paired, per image, A − random** (same test images, same seed):
  - the median difference;
  - the share of images where A is higher;
  - the share where A is lower.

All descriptive. The words "higher / lower / no clear difference" stay with B1's pooled F1, which this part does
not replace.

## 4. Thin cracks (inference on the final checkpoints)

**Width of the ground truth:**
- On each test mask at 256 px, as the model sees it (the loader's resize and threshold), take the medial axis
  (`skimage.morphology.medial_axis`).
- The local width at a skeleton pixel is 2 × its distance to the background.
- **Bins:** per dataset, the tertiles of all test skeleton-pixel widths, so thin / medium / wide each hold a third of
  the skeleton. They are computed from the test masks only, before any prediction is read, and saved with their
  pixel values.

**Measures per run** (predictions = argmax at 256 px, as in `evaluate`):
- **Thin recall (primary of this part):** the share of thin-bin skeleton pixels with a predicted crack pixel within
  2 px. Same for medium and wide.
- **clDice** (centre-line Dice; secondary, a topology measure for thin structures).
- **Fragmentation** (descriptive): predicted connected components per ground-truth component, on crack images.

**Contrasts** (words as in the pre-registration, section 8: all 3 seeds agree **and** the 95 % bootstrap interval of
test images excludes 0; per-image hit and total counts are pooled within each resample):

| # | A − B | question |
|---|---|---|
| T1 | thin recall: fixed_rl − random, dyn_rl − random, entropy − random, coreset − random, fixed_rl − rand_filt | does a selection method find thin cracks better? |
| T2 | [A − random] in thin recall − [A − random] in wide recall, same A | is the method's edge (or loss) larger on thin cracks? |
| T3 | thin recall: A − `full` (descriptive) | how far each arm is from all labels on thin cracks |

## 5. Annotation-cost proxy (logs and masks, CPU)

**Per pool image**, from its mask at 256 px through the loader's own pipeline:
- crack pixels;
- **traced length**: skeleton pixels, the length an annotator traces with a polyline (primary);
- number of crack components (≈ strokes);
- empty or not.

**Per run and cycle**, summed over the labelled pool images (initial set + every pick; indices mapped to files
through the run's own loader):
- labelled images;
- traced length;
- components;
- empty images.

R is the same for every arm and is reported apart.

**Contrasts:**
- **E1 (effort-matched):** F1 of A's final model − random's F1 at the same cumulative traced length.
  - Random's value at that length is interpolated linearly between its two neighbouring cycles, on pooled
    per-image counts.
  - A's length must lie inside random's range; otherwise E1 is "not comparable".
  - Same words as T1; A = fixed_rl, dyn_rl, entropy, coreset, rand_filt.
- **E2 (descriptive):** traced length of A's final labelled set ÷ random's, per seed: does A pick costlier images?

**Paper wording rule:**
- "Label savings" stay counted in images.
- Effort is described only through E1 and E2, as a proxy. The paper says the proxy is not measured annotation time.

## 6. Validity checks (before any contrast is read)

- **W1 · re-inference matches the logs.** For every run, inference of the final checkpoint must give the logged final
  per-image [tp, fp, fn]: pooled F1 within 1e-3 and the same counts on ≥ 99 % of images. A run that fails is
  reported and not read; if more than one run fails, stop and diagnose.
- **W2 · right checkpoint.** The checkpoint's stored config equals the run's config (name, seed, data), and its cycle
  is the run's last.
- **W3 · same mask pipeline.** For every test image, ground-truth crack pixels from the B6 pipeline = tp + fn in the
  run's log, exactly.
- **W4 · labelled sets.** The mapped labelled set has the size in `labeled_count`, with no image twice and no R or
  test image.

## 7. Compute and where

- **Parts 3 and 5:** CPU only, on NCC (logs fetched by `fetch_ham_B.sh`, masks on NCC). About 1 CPU-hour.
- **Part 4:** the checkpoints (≈ 43 GB) stay on Hamilton8. One GPU job reads the 72 final checkpoints, runs the
  test sets (DeepCrack 237, CrackSeg9k-pg 1,832, OmniCrack30k 2,080 images) and writes per-image hits, totals,
  clDice and component counts (small JSON, fetched add-only).
  - About 100,000 forward passes at 256 px plus skeletons on CPU: estimated **≈ 1 H200-h**, one job, 2 h limit.
  - Submitted only after every B1 + B3 job has finished.

## 8. Code needed before any B6 script reads a B1/B3 file

1. `scripts/revision/b6_masks.py`:
   - width bins (part 4);
   - per-pool-image cost stats (part 5);
   - W3, checked on the smoke logs now.
2. `scripts/revision/b6_infer.py` + `run_B6_ham.sbatch`:
   - inference, thin recall, clDice, components;
   - W1, W2.
   - Tested now on the three smoke checkpoints (`last.pth`), which must reproduce the smoke's logged counts. This is
     a 15-min, 1-GPU Hamilton8 test job, or CPU on NCC for DeepCrack's 237 images.
3. `scripts/revision/b6_read.py`: parts 3–5, contrasts, W4, charts.
4. CPU tests in `scripts/revision/tests/test_b6.py`:
   - width and recall on drawn lines of known width;
   - clDice on toy masks;
   - E1 interpolation on a made-up curve.

## 9. Questions (answered, Kamil 10 Dec ~18:50: "Yes, as recommended")

- **Q1 · width bins:** tertiles per dataset, computed from the test masks only. Their pixel edges are reported.
- **Q2 · primary cost proxy:** traced length (skeleton pixels). Crack area and components are secondary.
- **Q3 · real timings:** one descriptive sentence quoting the labelling-app minutes and line counts as a rough scale,
  with the caveat that they come from other images. No fit.
- **Q4 · compute:** approved. ≈ 1 H200-h for part 4 (one Hamilton8 job after every B1 + B3 job has finished), plus a
  test of the inference script on the three smoke checkpoints (≤ 15 min GPU, or CPU on NCC).

## Dated note, 10 Dec ~19:15 (implementation only; no rule changed; no B1/B3 file existed)

- W3 caught that the DeepCrack loader lists its test set, and the CrackSeg9k loader lists its pre-split folders
  (`val_source: dir`, i.e. the photo split, B2's and B5's folders), in directory order (`os.listdir`). That order
  differs between NCC and Hamilton8: the first NCC mask statistics (NCC job 1221740) had the same ground-truth pixel
  total as the smoke logs (672,172) but a different per-image order. They are kept in
  `results/revision_B6/masks_ncc_order_not_for_B1/` and not used.
- Pooled metrics do not depend on this order, and every arm of a dataset × seed runs on one cluster (V8). So no
  Group A or Group B reading changes. On Hamilton8 (Lustre) the order follows the file names: B2's four CrackSeg9k
  folders list their 7,126 pool images in the identical order (checked), so B2's fixed pool keeps its order too.
- For B6, the mask statistics (width edges, per-image ground truth, pool index → cost) are therefore computed on
  Hamilton8, where B1 and B3 run (`b6_masks_ham.sbatch`). W3 and W1 are checked there on the smoke runs before any
  B1/B3 run is read.
- The width tertiles cannot split exactly into thirds, because medial-axis widths take few distinct values
  (e.g. DeepCrack 49 / 19 / 32 % of skeleton pixels). The bins are kept as pre-registered (edges at the 1/3 and 2/3
  quantiles) and their shares are reported.

## Dated change, 10 Dec ~19:50: W1 tolerance (Kamil: "Yes, widen W1"; no B1/B3 file existed)

**Seen when written:** only the test of `b6_infer.py` on the three BN-fix smoke checkpoints, run on Hamilton8 CPU
(job 19707504). Pooled F1 matched the logs within 1.4e-5, but 85–92 % of images had identical [tp, fp, fn]. Every
other image differed by at most 2 pixels per count (no image by more than 5 pixels in total; ~1,300 predicted crack
pixels per image), which is argmax rounding between CPU and the logging GPU.

**W1 now reads:** re-inference passes if the pooled F1 is within 1e-3 of the logged final F1 **and** on ≥ 99 % of
test images every count (tp, fp, fn) is within 2 pixels of the logged count. A wrong model or a wrong image order
still fails (they move counts by hundreds of pixels). Everything else in the addendum is unchanged.

## Dated change, 13 Dec 23:11: part 4 on Hamilton8 CPU, now, on the 70 finished runs (Kamil: "Do b6 on cpu hamilton")

**Seen when written:** the B1 and B3 logs of 70 runs were fetched and read on 12 Dec (final F1, per-image counts in
the logs, the pre-registered contrasts; note `2026-12-12_groupB_B1B3_and_groupC_stage0_results.md`). No B6 output
exists: no thin-crack recall, clDice or component count of any run has been computed or seen.

**Why:** Hamilton8's only GPU node (gn1) has been drained since 12 Dec 01:32 (epilog error). The checkpoints (43 GB)
cannot move to NCC (24 GB free).

**Changes:**
1. Part 4 runs on Hamilton8 CPU (`scripts/revision/run_B6_ham_cpu.sbatch`, shared partition, an array of CPU jobs
   that each take every N-th run). Same script `b6_infer.py` (it falls back to the CPU). W1 already allows CPU-vs-GPU
   argmax rounding (dated change of 10 Dec, tested on CPU). A 15-min test on one DeepCrack run goes first.
2. It runs now on the 70 finished B1 + B3 runs, not after every B1 + B3 job. The two OmniCrack30k seed-42 runs being
   rerun (dyn_rl, rand_filt; Hamilton8 job 19709440) are inferred when they finish. Until then, every B6 contrast
   that needs them is "pending", as in the B1 reading.

Nothing else changes: metrics, bins, contrasts, words and checks W1–W4 as above.
- 23:15: 15-min test on Hamilton8 `test` (job 19737132, 3.5 min): rvB_deepcrack_random_s42, W1 ok (pooled F1 diff
  6.5e-6, 100 % of images within 2 px), W2 ok, 132 s for 237 images. Its output is kept (the array skips it). Seen:
  that one run's thin/medium/wide recall and clDice (printed by the script); no contrast computed.
- 23:15: array 19737133 (10 tasks, shared, 16 CPUs, 5 h limit) submitted; all 10 running. ≈ 15 job-hours in total.
