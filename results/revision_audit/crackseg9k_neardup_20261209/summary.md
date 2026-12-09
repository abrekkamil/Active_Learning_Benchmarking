# CrackSeg9k near-duplicate check and source allocation (9 Dec 2026)

Audit only. Job 1218542 (CPU, 3 min). Scripts: `scripts/revision/neardup_crackseg9k.py`, `photo_groups_crackseg9k.py`.
Split = the Group A split: pool 7,232 / R 100 / test 1,827 (official test). All 9,159 disk files mapped back to a source by exact pixels.

1. **Exact copies:** 169 pairs; 61 pool–test, 7 test–test, 101 pool–pool. All SDNET2018 non-crack textures (empty masks), plus 1 Rissbilder pool–pool.
2. **Near duplicates** (pHash ≤ 6 and pixel difference ≤ 12, fixed before running): 309 pairs; pool–test 108, R–pool 2, test–test 9, pool–pool 190. 67 test images have a near copy in pool or R. Sources: SDNET2018 239, Rissbilder 65, Volker 4, DeepCrack 1.
   - The sheets show the rule MISSES shifted crops of the same photo (pHash 7–8 with pixel diff ≈ 1.3 are visibly the same scene). So these counts are a floor.
   - Near-identical Rissbilder crops often have very different masks (mask Dice < 0.5 in 64 near pairs): label noise across overlapping crops.
3. **Photo-level leakage (the main finding):** most sources are crops of larger photos, and the crop name keeps the photo id. **1,528 of 1,827 test images (84 %) come from a photo that also gave train crops.** Crack500, SDNET2018, Volker 100 %; Masonry 90 %; DeepCrack 78 %; Rissbilder 69 %; GAPS384 56 %; CFD, Ceramic, CrackTree200 0 % (one image per photo). Photo ids are parsed from names; DeepCrack and Masonry rules are a best guess.
4. **Source allocation:** each source is split about 80/20 between train and test; R holds 1–36 images per source (Crack500 36, Rissbilder 24, SDNET2018 19).

Effect on Group A: every arm sees the same split, so arm-vs-arm comparisons stay fair, but absolute CrackSeg9k scores are optimistic (R1.1/R1.2). A photo-grouped split would need a dated addendum to the pre-registration.
