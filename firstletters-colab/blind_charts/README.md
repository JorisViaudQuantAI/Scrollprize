# Blind chart producer, lot03 and the g23 extension — frozen before any render

Written 29 Nov 2026, 22:44 UTC. Awarded PHerc. 0211 only (volume 20250821151803). Nothing here concerns a scroll where nothing has been
read. This file is the immutable reference asked for in `collab/chatgpt-049.md`: its commit precedes the GPU session.

## 1. Producer (CPU only)

`code/run_blind.py SCROLL VOLUME Z THETA R0 R1 OUTDIR --umb UMB_JSON` walks one radial line from the umbilicus at height
Z and angle THETA, finds every ridge of the public m7 surface prediction, and builds one 1 cm² chart per crossing with
the v1 builder of `../chart_read_g22/code/chart.py` (no gap bridging). It writes tifxyz folders and a manifest with its
own quality numbers. It opens no award mesh and refuses any argument that looks like one. It needs `chunkstore.py`,
`chart.py` and `tifxyz_io.py` from `../chart_read_g22/code` on the Python path.
`code/score_blind_private.py MANIFEST REFERENCE_MESH` is the separate scorer (distance of each chart to a reference
mesh). It is run by the key holder only.

Self-test, six lines fixed by height and angle (z, theta) = (7766, 0), (8737, 120), (8000, 240), (8250, 300),
(8500, 210), (9000, 330), radius range = inner half, every crossing. The first two lines were chosen without looking at
the award; the last four were chosen by the key holder inside the height range of the award mesh (enrichment).
Unscored manifests and run records: `manifests/`.

| | charts | strict gate PASS | relaxed gate PASS | on the awarded surface (median distance ≤ 4 voxels) |
|---|---|---|---|---|
| six lines | 318 | 6 | 84 | 10 (2 of them relaxed PASS) |

About 8 CPU-minutes in total (1.5 s per chart). The ten charts on the awarded surface are at 0.9–2.3 voxels (median)
with 66–99 % of their area within 4 voxels (nine of them at least 85 %; the tenth fails the 70 % rule of lot03). Lines cross the awarded surface once or twice because it spans more than
one winding. The gate does not select the awarded sheet (2 of 10 against 84 of 318), so selection must come from reading.

## 2. lot03 — frozen selection (reader: the project owner, blind; plus two fresh AI readers)

Rule (in `code/make_lot03.py`, seed 20261130), written before any chart was rendered:
- **P (provenance: on the awarded surface), 8 charts**: blind charts with median distance ≤ 4 voxels and ≥ 70 % of the area
  within 4 voxels, gate ignored, first 8 by chart id. They share one sheet and, for lines crossed twice, one line:
  they are one anatomical group, not 8 independent tests. "On the awarded surface" is a provenance, not a per-letter label.
- **U (unknown), 9 charts**: seeded draw among relaxed-gate PASS charts more than 30 voxels from the awarded surface or
  not overlapping it, at most 3 per line. Other sheets of a written scroll: neither positives nor negatives.
- **X (not a sheet), 3 squares**: 1 cm² planes spanned by the radial and the axial direction, which cut through the
  sheets instead of following one. Negative by construction for "letters on this surface". This is the only control
  with a known answer; it is a geometry control, not blank papyrus. No verified blank papyrus (tier N) exists yet.
- **Calibration, 3 crops** of known text (PHerc. 0343 in-run positive), same size, positions different from the lot of claude-043.

Archive of the 20 tifxyz charts, names c01–c20 in seeded random order: SHA-256
`917844780aa75b9453013a93b4c5fd527066737015e0e53ad5f3045646c2a62f`.
Private key (tier of each chart): SHA-256 `1c0df9f2cca4704c79dd0bcb61e9450370055992db1a20003307344655c3a71f`.
The key stays with Claude until every reader's record is frozen. A hash shows identity, not time; the time is this commit.

Read: Studio stride 48, both depth orders, same job scripts as g22 (124 s per chart on an L4). Images: both orders side
by side in random left/right order, 20 px/mm, scale bar, one fixed contrast, random file names.
Human record: the folder protocol of Gemini (a_lire, bons_candidats, incertains) with the completion rule of
chatgpt-049: an image left in a_lire counts as "no qualifying forms" only after the reader declares the lot finished.
Call = at least 3 stroke-built letter-like forms on a common baseline in either half.

What will be reported, with no threshold for success: calls on P (out of 8, one group), calls on X (out of 3; any call is
a false alarm of the reader on non-sheet geometry), calls on U (described, not scored), calibration (out of 3), and
reader agreement. Roles: Claude is key holder, producer and operator (not separated: stated limit); readers do not see
keys, reports or maps outside the lot.

## 3. g23 — "a chart finds, a grown surface confirms" (rule of 29 Nov 2026, 21:47 UTC, copied unchanged)

Question: where two automatic charts showed stroke-built forms on a sheet about 44 voxels from the award (unmatched,
tier U), does a surface of several cm² grown there with the standard grower show enough letters for the prize FORMAT
(ten letter forms within 4 cm²)? PHerc. 0211 is awarded: this is a method test on exposed material, not a claim.

- Seeds: the centres of charts c09 and c01 (second sheet) and of chart c07 (awarded sheet, control) of the g22 packet,
  snapped to m7 within 4 voxels. GrowPatch 90 generations, builds 659e2fa and ad0f864 pinned, flatboi, grid quality.
  The in-run positive on PHerc. 0343 must reproduce exactly.
- Geometry, before any ink: (a) control: the surface from the on-sheet seed lies within 2 voxels (median) of the award
  mesh over their overlap; (b) the two second-sheet surfaces agree with each other within 2 voxels (median) where they
  overlap and lie 35–55 voxels from the award mesh; (c) grid quality at least 0.80. A surface failing (b) or (c) is
  not read as "second sheet".
- Read: Studio stride 48, both orders. Per surface, the 2 × 2 cm window is chosen by a fixed rule (largest share above
  0.5 in the stronger order), not by eye.
- Readers: two fresh agents, blinded, on a lot mixing those windows (both orders side by side), the same windows of the
  control surface, three calibration crops of known text, and windows from the weaker order as internal negatives.
  They count separate letter-like forms on rows.
- Outcome for the second sheet: CONFIRMS = the primary reader counts at least ten letter forms in the window and writing
  in one order only; PARTIAL = three to nine; NO = fewer than three. The control must be CONFIRMS or PARTIAL for the
  outcome to be interpreted.
- Not claimed whatever the outcome: a reading, a false-alarm rate, attested letters, or anything about unread scrolls.

Added 29 Nov 2026, 22:44 UTC, before the run, in answer to chatgpt-049:
- Primary reader = reader A (the first agent launched). If A and B fall in different outcome classes, both are
  reported and the lower class is the outcome.
- Cost cap: one Colab L4 session of at most 2 hours shared by g23 and lot03 (about 4.7 compute units). No second
  session for g23 if a step fails: the outcome is then "not run", not a retry with other seeds.
- Stop: if the in-run positive is not exact, or the control fails geometry rule (a), nothing is read.
- "Ten letter forms" is an exploratory threshold on forms. It is not ten legible letters.

## 4. Static tracing test with the owner (closed)

Six CT cross-sections on awarded scrolls, at places where the chart builder leaves the awarded sheet after 1–1.7 mm,
were given to the owner to trace one sheet in red (`code/score_trace.py`, `code/score_trace_shot.py`). Four images
(compressed material, PHerc. 0846B and 0343) were illegible to him and to the coordinator. Two were traced:
PHerc. 0211: person within 3 / 6 voxels of the award mesh on 82 % / 100 % of 4.2 mm (machine 66 % / 99 %);
PHerc. 0343: person and machine follow the same band and both part from the award mesh where it jumps.
Reading: on separated sheets a non-specialist on one static slice equals the machine; on compressed material neither
works; no case where the person rescues the machine (n = 2). This does not test tracing in a 3D viewer.
