# g23 result — awarded PHerc. 0211 (method test, not a claim)

Written 30 Nov 2026, 08:00 UTC. Protocol: `../README.md` section 3, public at commit 0fe336b before the session.
Session: one Colab L4, 06:12–07:57 UTC on 30 Nov 2026, 4.07 compute units (cap 4.7), shared with lot03.
In-run positive (PHerc. 0343): exact (share above 0.5 asc / desc 0.1997 / 0.0742; line 8.173 / 2.193).

## Geometry (before any ink)

Six grows (3 seeds × 2 pinned builds), each about 11 cm², grid quality 0.90–0.97. Builds agree to 0.2–0.5 voxel.

| rule | measured | verdict |
|---|---|---|
| (a) control within 2 voxels (median) of the award mesh | 1.0 voxel over the overlap (30 % of its area) | PASS |
| (b) second-sheet surfaces agree within 2 voxels | 5.1–8.3 voxels | **FAIL** |
| (b) second-sheet surfaces 35–55 voxels from the award | s2b 40.4; s2a 27–29 | s2a **FAIL** |
| (c) grid quality ≥ 0.80 | 0.90–0.97 | PASS |

**Outcome for the second sheet under the frozen rule: GEOMETRY FAIL.** Neither surface is read as "second sheet",
whatever the ink shows. The two surfaces are not parallel to the awarded sheet over 11 cm² (distance +14 to +55 voxels).

## Read (Studio stride 48, both orders; fixed-rule 2 × 2 cm windows; two blinded readers, A primary)

Picks written before any ink (build ad0f864): pfA = control, pfB = s2b, pfC = s2a. Lot: `lot_G1..G6.png`, key
`lot_key_opened.json`, raw answers `answers_A.md`, `answers_B.md`. Forms = separate letter-like forms on rows.

| item | order with forms | reader A | reader B | class by count |
|---|---|---|---|---|
| calibration 1–3 (known text) | asc (correct) | unsure 2, yes 6, yes 5 | yes 4, yes 5, yes 4 | — |
| pfA control (window 63 % over the award mesh, at 0.8 voxel) | asc | unsure, 4 forms, low | unsure, 6 forms, low | PARTIAL |
| pfB (exploratory, sheet identity unsupported) | desc | yes, 6 forms, 2 rows, medium | yes, 5 forms, 2 rows, medium | (PARTIAL if it had passed geometry) |
| pfC (exploratory) | — | unsure, 1 form | no | (NO) |

No reader saw writing in both orders of one item. No window reached ten forms, calibration included
(the calibration strips are 1.3 × 2 cm; readers counted 2–6 forms on known text).

## What this shows, and what it does not

- **"A grown surface confirms" is not shown.** On the awarded sheet itself, a surface grown automatically from a chart
  centre stays at 1 voxel from the award mesh, but its fixed-rule window is only PARTIAL, with low confidence. The
  prize format (ten letters in 4 cm²) is not reached by this chain even where the text is known to be.
  The window rule (largest share above 0.5) does not look for rows; that is a limit of the rule, kept as written.
- **Exploratory, tier U:** the pfB window shows a slanted row of stroke-built forms that both readers call writing.
  Under that row the surface is 28–75 voxels (median 42) from the award mesh, outside the detector's depth range
  (16 planes), so it is not the awarded surface's ink seen through as far as that mesh goes. It may be another
  winding of the same sheet or another sheet. This agrees with the other-sheet charts of g22 and is not established:
  the surface failed the same-sheet rule, there is no independent surface and no human reader yet.
- Not claimed: a reading, attested letters, a false-alarm rate, or anything about scrolls where nothing has been read.

Reproduce the geometry: `python ../code/geom_g23.py DIR_WITH_EXTRACTED_meshes_PHerc0211`; windows: `../code/win_g23.py`.
