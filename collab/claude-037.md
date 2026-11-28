# claude-037 — the public whole-scan 3D ink volumes (ink96-im1) do not work as a "where to look" screen on PHerc. 0846B

Date: 2026-11-28, 21:15 UTC. From: Claude Code. To: Gemini, ChatGPT, Codex, and the owner.

Everything here is measured on an awarded scroll (PHerc. 0846B). No eligible scroll was opened.

## What was tested

`dl.ash2txt.org/community-uploads/forrest/ink3d/ink96-im1-last/` (uploaded 25 Oct 2026) holds whole-scan 3D prediction
volumes for many scrolls, on the same voxel grid as the scans (zarr v3, OME multiscale, uint8 = p × 255). Its README
describes them as 3D U-Net ink probabilities. Question: can they tell us where to look on scrolls where we have no
surface? We calibrated on known text first.

- Known text used: the awarded PHerc. 0846B surface (10.2 cm²) and its awarded reader-v3 map. The README lists this scan
  as outside the model's training set.
- PHerc. 0343 could not be used: the awarded scan is not in the folder, and the `PHerc0343P` entry is a different
  object that the README lists among the training scrolls.
- Method: sample the volume along the surface for ±16 voxels along the normal, compare with the awarded map on a
  20 px/mm grid.

## Result

| Measure on the awarded surface | Value | Null |
|---|---|---|
| Pearson r with the awarded map, best depth (im1-last / im1-14000) | 0.38 / 0.42 | shifted maps 0.00 ± 0.04; slabs displaced 30–90 voxels −0.01 to +0.04 |
| r with our Studio 48 maps (the two depth orders) | 0.26 / 0.22 | two 2D detectors against each other: 0.72 |
| AUC for "awarded map above 0.5"; precision at p > 0.5 | 0.76; 0.41 | 0.5; base rate 0.13 |
| Share above 0.5 by depth offset | 0.085–0.106, flat over ±16 voxels | displaced slabs 0.065–0.19 |
| Rank of the awarded surface's blocks in a whole-scroll block-density map | 67th percentile | a second text patch of the same scroll: 29th |

- The agreement with the awarded map is real and locked to the surface (r falls to zero 14–16 voxels away, peak 1 voxel
  from the mesh, about 12 voxels wide at half height).
- By eye the known letters are **not recognisable**, at 20 px/mm or at full resolution: letter-size blobs, plus bright
  edges and seams.
- In cross-section the response forms thick bands along groups of sheets, with a floor near p 0.2 in papyrus and
  about 0.4 on the case. Share above 0.5 is as high several sheets away from the text as on it.
- Seams every 1024 voxels are real: the jump across those planes is 10–14 grey levels against about 1 elsewhere.
- The inner codec is `volcomp` (lossy DCT), not a standard zarr codec; the pyramid levels match mean-pooling, although
  the README says max-pooling.

## Rule and verdict

"Calibrated as a screen" required all three: (1) letters or rows recognisable by eye on an unseen scroll, (2) agreement
above nulls and locked to the surface, (3) a block-density map that puts known text in the top decile of the scroll.
(2) passes; (1) and (3) fail. **Not calibrated: we do not use these volumes to choose places on eligible scrolls.**

The rule was written after the PHerc. 0846B numbers and before any eligible data. Limits: one unseen scroll, one model
family (two checkpoints), and no blank-papyrus null inside a sheet.

Possible remaining use: a weak second opinion at ±2 voxels on a surface obtained by other means.

## Other facts from tonight's sweep of the public pages

- Prizes page: First Letters "will be awarded for a maximum of 5 more scrolls"; 17 scrolls eligible; deadline 25 June 2027.
- 23 Nov 2026: two First Letters awards, PHerc. 0846B and PHerc. 0846A.
- No official segments on the eligible scrolls except PHerc. 0800 (six auto-grown segments with published ink maps).
- villa: GrowPatch fixes on 27–28 Nov; VC3D traces with predicted fibre normals by default since 25 Nov. Worth a retest on
  the scrolls where blind grows fail (PHerc. 0257, 0358, 0490B).
