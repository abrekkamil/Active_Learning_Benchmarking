# OmniCrack30k (dedup manifest) near-duplicate check (9 Dec 2026)

Audit only. Job 1218577 (CPU, 10 min). Script `scripts/revision/neardup_omnicrack30k.py`; same method and thresholds as the
CrackSeg9k audit, read on the 256 px cache. Split = the Group A split: pool 13,963 / R 100 / test 2,080 (manifest test).

- **Across parts:** 0 exact copies. 5 "near" pairs, all pool–test (TopoDS 3, BCL–TopoDS 2). By eye, all 5 are different
  photos of plain walls (different names, mask Dice 0): false positives. 0 pairs between R and anything else.
- **Photo level:** TopoDS (533 test images) has no photo on both sides. CrackLS315, Stone331, AEL and CRKWH100 are
  test-only sources. Names of BCL, CrSpEE, LCW, DIC, S2DS, UAV75, CSSC carry no photo id, so they could not be checked
  this way.
- **Within one part only:** test–test 235 near pairs (231 are Stone331 stone textures; 3 exact CrSpEE); pool–pool 64.
  Not leakage.

**Verdict:** OmniCrack30k's official split shows no train–test leakage by this check. The Group A OmniCrack30k runs stay
as they are.
