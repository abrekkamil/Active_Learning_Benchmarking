# DeepCrack photos inside the deduplicated OmniCrack30k (10 Dec 2026)

Audit only. NCC CPU job 1221853 (3 min). Script `scripts/revision/neardup_deepcrack_in_omnicrack30k.py` (f08fcfc): pHash +
64x64 grey difference (near = pHash <= 6 and difference <= 12, as in the CrackSeg9k / OmniCrack30k audits), each DeepCrack
image in its 8 rotations/flips, originals on both sides. Compared: DeepCrack train 300 + test 237 vs the 18,896 images of
the dedup manifest (pool 13,963, R 100, test 2,080, unused 2,753).

- **Positive control passes:** OmniCrack30k's own `DeepCrack` subset (529 images; dropped by name from the dedup manifest)
  is found 519/529 (98 %), all exact or near-exact (pHash 0). So a "no match" below is meaningful for whole-image copies.
- **Dedup set:** 6 near pairs, all in the OmniCrack30k **pool**, all against DeepCrack **train** images. By eye
  (`sheet_near_in_dedup.png`): 5 are the same photo (CSSC 3, CrSpEE 2; pHash 0–4; 2 of the CSSC copies are rotated 90°, so the rotation step mattered). They are copies of 4 DeepCrack images (11188 appears twice in CrSpEE), 1 is a different photo (BCL, at the
  threshold: pHash 6, difference 11.99) → false positive.
- **No DeepCrack test image** has a copy in any part of the dedup set; no copy in the OmniCrack30k reward set or test set.
- **Effect on the paper:** none on any run. Each dataset is trained and tested separately, so a copy across datasets is not
  leakage within a run. Report it in the dataset section: 5 of 13,963 OmniCrack30k pool images (0.04 %) are copies of
  4 DeepCrack training images (summary.json counts 5 DeepCrack images because it includes the BCL false positive).
- Not covered: crops or partial views (whole-image hashes only).
