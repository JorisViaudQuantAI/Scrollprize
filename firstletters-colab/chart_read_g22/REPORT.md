# 42 — Radial cores of small local charts: CPU feasibility on awarded scrolls

Started 2026-11-29 16:36 UTC (date -u). Awarded scrolls only (PHerc. 0211, 0846B, 0343). Public data: the m7 surface
prediction (open-data bucket, level 0) and the awarded meshes. Tests proposal P1 of collab note claude-040.

## 0. Gate and pass rule (written before any chart was built or scored)

Chart: a height field h(u, v) over a tangent plane (u roughly along the scroll axis, v across), square of
1068 x 1068 voxels (10 x 10 mm at 9.362 um; 1157 voxels on PHerc. 0343 at 8.64 um), grid step 6 voxels
(179 x 179 cells), h measured along the plane normal.

Gate for a usable chart (all four):
1. valid share >= 60 % of the square's cells, counting only cells 4-connected to the centre cell;
2. no jump: for every valid cell with valid neighbours on both sides along u (or v), the residual
   |h(i) - (h(i-1) + h(i+1))/2| <= 3 voxels (a tear or a hop to the next sheet shows as a residual near the sheet
   pitch; a slope does not). Charts with any such violation fail. The raw neighbour difference |dh| is reported too;
3. shear: >= 80 % of valid cells have shear <= 8 degrees (shear = deviation from 90 degrees of the angle between the
   3-D edges along u and v, i.e. the same 8-degree rule as gridq.py, computed directly from the height field);
4. stretch: >= 90 % of valid cells have area stretch sqrt(1 + |grad h|^2) <= 1.25 (slope <= 37 degrees),
   so an orthographic render of the chart is readable without re-flattening.

Scores against the award mesh (used only to choose lines and to score): point-to-plane distance from each chart cell
to the nearest award-mesh point (mesh upsampled to about 5 voxels; cells whose foot point is off the mesh, lateral
offset > 10 voxels, are not scored).

Pass rule (CPU part, from claude-040 P1): on at least 2 of the 3 scrolls a chart exists whose median distance to the
written sheet is <= 2 voxels with >= 60 % of the square valid, AND, on those scrolls, at least half of the ridge
crossings that got a chart yield a chart that passes the gate. If only PHerc. 0211 is done, that scroll's outcome is
reported and the rule is "not yet decided".

The section above was written at 16:36 UTC, before any chart was built. One parameter was set after a first look at
ray profiles but before any chart was scored: the merge threshold (a run longer than 8 voxels along the normal is a
merged sheet; m7 ridges are 3.5–5 voxels wide). Nothing in the gate or the rule was changed afterwards.

## 1. What was built (code under `<work>/core/code/`)

- `chunkstore.py`: anonymous GETs of m7 level-0 chunks (192³, blosc) with a disk cache.
- `core_lib.py`: radial ray from the axis at height z, m7 sampled every 0.5 voxel, ridge crossings = runs of
  foreground (centre, width); award-mesh scorer (mesh upsampled ×4 bilinear, point-to-plane distance to the nearest
  node, foot point off the mesh if lateral offset > 10 voxels).
- `chart.py`: the chart builder. Normal from the structure tensor of m7 in a 49³ box (gradient σ 1.5, tensor σ 6),
  oriented outward; frame t1 = z projected on the tangent plane, t2 = n × t1. Height field grown ring by ring from
  the centre (step 6 voxels, 179 × 179 cells; 193 × 193 on PHerc. 0343): prediction = least-squares plane through the
  valid cells already done within 2 cells; m7 sampled along n at prediction ± 8 voxels; the run nearest the prediction
  is accepted if its centre is within 3 voxels (continuity), rejected as merged if longer than 8 voxels; cells with no
  valid done neighbour within 2 cells are "unreached". Output: x, y, z per cell (0 = invalid), validity mask (only the
  component 4-connected to the centre), state map (valid / lost / merged / unreached), gate numbers.
- `run_core.py` (one line: crossings, charts within K crossings of the award crossing, scores), `summarize.py`,
  `posthoc.py` (gate variants, Section 4), `figs.py`, `export_tifxyz.py`.

Axis used: PHerc. 0211, a hand-traced scroll axis from our earlier work (interpolated in z); PHerc. 0846B, the
volume centre (3929.5, 3929.5), as the award's public README states it used; PHerc. 0343, the umbilicus published
in the award repository. Award meshes: PHerc. 0211 winner mesh; PHerc. 0846B winner segment; PHerc. 0343 the two
official spiral-fit meshes joined at their seam. Lines: through award-mesh nodes in the text area (0211: rows 30–55
of 86, five columns spread over both turns of the mesh; 0846B: three nodes inside the eight text rows; 0343: three
letter boxes), only where the mesh normal is within about 20° of radial.

Run: 11 lines, 515 charts (0211: 5 lines × ±40 crossings = 297 charts, plus every crossing of line 2 = 80 charts;
0846B and 0343: 3 lines × ±20 crossings = 95 and 123 charts). Outputs: `<work>/core/out/<scroll>/line<n>/`
(`crossings.json`, `charts.json`, `charts/c###.npz` with xyz, valid, state, distance map; `tifxyz_c###/` for the
award-crossing chart; `slice_line<n>.png`, `chart_dist_line<n>.png`), tables `out/<scroll>/table.tsv`,
`out/summary.json`, `out/posthoc_gate_variants.json`.

## 2. Ridge crossings along the radius

| Scroll, line | z | R at mesh (vox) | crossings on ray | spacing median [p10, p90] | ridge width | nearest crossing to award sheet, along ray |
|---|---|---|---|---|---|---|
| 0211 L1 | 8073 | 397 | 79 | 15.8 [10, 25] | 3.5 | 1.96 |
| 0211 L2 | 8357 | 451 | 80 | 18.8 [12, 32] | 4.0 | 1.78 |
| 0211 L3 | 8656 | 519 | 73 | 16.5 [11, 32] | 4.0 | 0.83 |
| 0211 L4 | 8478 | 327 | 71 | 15.5 [10, 25] | 4.0 | 0.31 |
| 0211 L5 | 8071 | 394 | 78 | 16.5 [10, 29] | 3.5 | 1.61 |
| 0846B L1 | 6566 | 590 | 55 | 13.8 [10, 20] | 4.0 | 0.10 |
| 0846B L2 | 4598 | 407 | 36 | 15.8 [13, 21] | 4.0 | 0.12 |
| 0846B L3 | 3489 | 416 | 42 | 13.0 [9, 23] | 3.5 | **8.11** (no m7 ridge at the written sheet on this ray) |
| 0343 L1 | 10648 | 805 | 99 | 19.5 [10, 62] | 5.0 | 0.72 |
| 0343 L2 | 10452 | 913 | 110 | 19.5 [12, 38] | 4.5 | **7.18** |
| 0343 L3 | 10741 | 679 | 110 | 16.0 [11, 28] | 4.5 | 0.71 |

(a) A crossing within 2 voxels of the written sheet exists on 9 of 11 lines (0211 5/5, 0846B 2/3, 0343 2/3). On the
two misses the m7 ridge of the written sheet is absent or displaced on the ray itself, although the chart seeded at
the nearest crossing still lies on the sheet over most of its area (below). On 0211 the award mesh spans two turns,
so on lines 1–3 two adjacent crossings both lie on it.

## 3. Charts against the award mesh

(b) Chart seeded at the award crossing (rel 0); distance = |point-to-plane| to the award mesh in voxels; share within
2 voxels by distance from the chart centre.

| Line | valid | median | ≤ 2 | ≤ 4 | ≤2 at 0–2 / 2–4 / 4–6 / 6–8 mm | gate valid / jump / shear / stretch | largest passing centred square |
|---|---|---|---|---|---|---|---|
| 0211 L1 | 0.85 | 2.57 | 0.40 | 0.61 | 0.53 / 0.46 / 0.27 / 0.19 | ✓ / ✗ / ✓ / ✗ | 4.5 mm |
| 0211 L1 (rel −1, other turn) | 0.85 | 0.96 | 0.83 | – | no slide | ✗ (jump, stretch) | – |
| 0211 L2 | 0.90 | 1.22 | 0.74 | 0.97 | 0.73 / 0.72 / 0.75 / 0.78 | ✓ / ✗ / ✗ / ✗ | 4.5 mm |
| 0211 L3 | 0.94 | 1.28 | 0.70 | 0.94 | 0.86 / 0.76 / 0.62 / 0.60 | ✓ / ✗ / ✓ / ✗ | 8.4 mm |
| 0211 L4 | 1.00 | 1.66 | 0.57 | 0.78 | 0.77 / 0.62 / 0.49 / 0.52 | ✓ / ✗ / ✓ / ✓ | 7.3 mm |
| 0211 L5 | 0.95 | 0.91 | 0.84 | 0.98 | 0.89 / 0.81 / 0.84 / 0.94 | ✓ / ✓ / ✗ / ✗ | 3.4 mm |
| 0846B L1 | 0.97 | 0.53 | 0.80 | 0.81 | 0.90 / 0.80 / 0.78 / 0.66 | ✓ / ✗ / ✓ / ✓ | 2.2 mm |
| 0846B L2 | 0.85 | 1.03 | 0.59 | 0.63 | 0.72 / 0.57 / 0.56 / 0.64 | ✓ / ✗ / ✓ / ✓ | 0 |
| 0846B L3 (nearest crossing 8 vox off) | 0.82 | 3.29 | 0.43 | 0.53 | 0.17 / 0.32 / 0.56 / 0.59 | ✓ / ✗ / ✓ / ✓ | 1.7 mm |
| 0343 L1 | 0.45 | 1.11 | 0.64 | 0.75 | 0.80 / 0.61 / 0.53 / – | ✗ / ✗ / ✓ / ✓ | 2.1 mm |
| 0343 L2 (nearest crossing 7 vox off) | 0.63 | 0.72 | 0.87 | 0.96 | 0.90 / 0.87 / 0.84 / 0.92 | ✓ / ✗ / ✗ / ✗ | 2.6 mm |
| 0343 L3 | 0.34 | 0.78 | 0.75 | 0.81 | 0.79 / 0.66 / 0.81 / 0.96 | ✗ / ✗ / ✗ / ✗ | 0 |

Charts with median ≤ 2 voxels and ≥ 60 % valid: 0211 8 (in all 5 lines), 0846B 2, 0343 1. So the first half of the
pass rule holds on all three scrolls.

(c) Neighbouring charts: median signed distance to the award mesh for rel −4 … +4, e.g. 0211 L2: +45, +29, +15, +0.8,
+1.1, −14, −30, −46, −73; 0846B L1: +51, +40, +37, +16, +0.1, −12, −24, −36, −47; 0343 L3: +65, +46, +28, +14, 0.0,
−13, −29, −41, −58. Neighbours sit at multiples of the local pitch (12–19 voxels) within a few voxels, so each chart
stays on its own sheet over most of its area; a skipped or doubled step (0846B L1 −3/−2 at +40/+37) is a missed or
duplicated m7 ridge.

(d) Gate pass share (gate as written): **0211 4 of 297 (1.3 %); 0846B 0 of 95; 0343 0 of 123**; full line 0211 L2
(all 80 crossings): 0 of 80. Component pass shares over all charts of a scroll: valid ≥ 60 %: 0211 0.70, 0846B 0.86,
0343 0.11; jump: 0.03, 0.08, 0.09; shear: 0.79, 0.93, 0.41; stretch: 0.46, 0.93, 0.23.

(e) Cost: CPU 1.5–1.9 s per chart (median; p90 2.2 s) on one core, about 2.5 s wall with cold chunk cache. Full core
of 80 charts (0211 L2): 113 s CPU. Data: 15–150 MB of compressed level-0 m7 chunks per line of 40–60 charts
(1.1 GB in total for the 11 lines, overlapping lines share chunks); a full core of 80–110 charts is about 150–250 MB.
CPU is not the limit: a core costs about 2–4 CPU-minutes.

**Verdict on the pass rule as written: FAIL.** Part 1 (an on-sheet chart with median ≤ 2 voxels and ≥ 60 % valid) holds
on 3/3 scrolls; part 2 (at least half the crossings yield a gate-passing chart) fails on 3/3 (best 1.3 %).

## 4. Why the gate fails (failure modes), and post-hoc variants (diagnostic only, not the rule)

1. **Jump residuals (all scrolls).** Almost every chart has a few cells whose second difference exceeds 3 voxels
   (median 53, 134 and 35 cells per chart on 0211, 0846B, 0343, of about
   28 000 valid cells, i.e. under 1 %): isolated wrong picks where the m7 ridge is jagged, branches,
   or briefly touches a neighbour. The zero-tolerance jump rule then fails the chart.
2. **Curvature at small radius (0211, 0343).** At radius 3–9 mm a flat 10 × 10 mm chart needs slopes above 37° at
   its edges: stretch fails in 54 % (0211) and 77 % (0343) of charts; the largest centred square passing the full gate
   has a median side of 1–2 mm, and up to 9.5 mm in the best charts. On the flattened, outer-wrap 0846B stretch and
   shear pass in > 90 % of charts.
3. **Ridge gaps and merges (0343 mainly).** On 0343 the m7 has blobby merged zones and gaps; growth stops and a median 41 %
   of cells stay unreached, so only 11 % of charts reach 60 % valid. Merged cells are rare (≈ 1 % of cells) because
   merges mostly stop growth before they are entered.
4. **Sliding to a neighbour.** Of the 12 charts seeded within 2 voxels of the award sheet, 2 slid (half of an annulus
   farther than half a pitch from the sheet) at 4.0 mm (0211 L1) and 5.5 mm (0343 L1); the other 10 stay on the sheet to
   their scored edge (≤ 7.5 mm). Neighbour medians show the same: charts mostly stay on their own sheet.
5. **Written-sheet ridge missing on the ray** (2 of 11 lines, 0846B L3, 0343 L2): no crossing within 2 voxels; the
   nearest chart was still on the sheet over most of its area in 0343 L2 (median 0.72) but not in 0846B L3 (3.3).

Post-hoc gate variants on the same charts (`posthoc.py`; share of charts passing):

| Variant | 0211 | 0846B | 0343 |
|---|---|---|---|
| V0 gate as written | 0.013 | 0.000 | 0.000 |
| V1 jump rule tolerating ≤ 1 % of valid cells | 0.37 | 0.76 | 0.06 |
| V2 = V1 on the central 6 × 6 mm | 0.56 | 0.82 | 0.15 |
| V3 = V1 without the stretch rule | 0.57 | 0.77 | 0.07 |

These are diagnostics chosen after seeing the data and do not change the verdict. They say where the work is:
an outlier filter on h (or a smoothing pass) and a curved chart (a cylinder or a re-flattened patch instead of a
plane) would likely put 0211 and 0846B above half; 0343 needs gap bridging on the m7.

## 5. What was not done

- No ink reading of the charts (GPU part of P1); no blinded decoy test.
- No blind cores (award hidden) to measure a per-core hit rate.
- Charts are planar height fields; a curved chart was not tried.
- 0846B and 0343 used ±20 crossings, not ±40; only one full core (0211 L2).
- The 0846B axis is the volume centre, so "radial" lines there are only roughly normal to the sheets.

Finished 2026-11-29 16:53 UTC (date -u). Chunk caches (about 1.05 GB) deleted after the run.

---

# Version 2 (added 2026-11-29; the v1 sections above are unchanged)

## V2.0 Gate v2, rule v2 and test design (written at 16:58 UTC, before any v2 chart on a test line)

Builder v2 (`core/code/chart2.py`, `flat.py`, `run_core2.py`): locally updated tangent frame (each cell predicted
by a least-squares affine fit of the cells already done within 3 cells; search along that fit's normal), gap bridging
(predicted position, flagged, chains of at most 3 cells), robust pass (5 × 5 median of x, y, z; a cell more than
2 voxels off the filtered surface along its normal is re-snapped within ±2 voxels or dropped), then ARAP flattening
with the public CPU flattener (`gemini_lane/arap_flatten_tifxyz.py`, `arap_flatten_grid`, 30 iterations, imported
read-only) and regridding of the flattened chart to a 4-voxel step.

Gate v2 (a chart passes if all hold):
1. valid (snapped or bridged) and 4-connected to the centre: >= 60 % of the 10 × 10 mm parameter square;
2. bridged cells <= 10 % of the valid cells;
3. after ARAP flattening (4-voxel grid), >= 80 % of the cells have |shear| <= 8 degrees, with the gridq.py shear
   formula and the grid axes spanning about 1.5 mm (40 cells at 4 voxels; gridq.py's 8 cells at 20 voxels);
4. outlier cells before filtering are reported and do not fail a chart.

Rule v2: the v1 two-part rule, evaluated on NEW lines only: on >= 2 of 3 scrolls a chart with median distance to the
award mesh <= 2 voxels and >= 60 % valid, AND on those scrolls >= half of the charted crossings (+-20 around the
award crossing) pass gate v2.

Tuning set: PHerc. 0211 lines 1–5 of v1 (charts at rel −4 … +4 only). Test set, chosen before any v2 result on them,
award-mesh nodes (row, col) in the text area with the mesh normal within about 30° of radial:
- PHerc. 0211: (65, 20), (72, 230), (70, 140) — heights z 8761, 8908, 9005 (v1 lines: z 8071–8656);
- PHerc. 0846B: (60, 150), (125, 145), (205, 145) — z differ from v1 lines (rows 75, 175, 230);
- PHerc. 0343: letter boxes centred at nodes (64, 112), (69, 41), (88, 147) (v1 used boxes at (43, 261), (51, 186),
  (93, 130)).
The code is frozen (sha256 of the code files recorded in V2.1) before the test lines are run.

## V2.1 Tuning and freeze

Tuning on PHerc. 0211 lines 1–5 (rel −4 … +4, 45 charts) needed no parameter change: gate v2 pass 44/45; the award
crossing chart had median 0.9–2.4 voxels, ≥ 99 % valid, 0–4 % bridged, outlier cells before filtering 0–0.1 %.
Code frozen at 17:00 UTC; sha256 of chunkstore, core_lib, chart, chart2, flat, run_core, run_core2 and of the two
repo files used (arap_flatten_tifxyz.py, grid_quality_audit.py) in `core/out/v2_freeze_sha256.txt`.
Observation from tuning, stated before the test: after ARAP flattening and regridding the shear condition is met by
every chart that reaches it (≥ 99 % of cells ≤ 8°), so gate v2 in practice tests valid share and bridged share only.

## V2.2 Results on the new (test) lines, ±20 crossings, frozen builder

| Line (node, z) | pitch | nearest crossing, along ray | award-crossing chart: median / ≤ 2 vox / valid / bridged | slide | gate v2 pass | bridged median |
|---|---|---|---|---|---|---|
| 0211 n1 (65, 20), 8761 | 17.1 | **3.66** | 2.07 / 0.48 / 1.00 / 0.01 (rel −1: 1.16 / 0.74) | – | 29/41 | 0.04 |
| 0211 n2 (72, 230), 8908 | 14.9 | 1.10 | 1.13 / 0.75 / 1.00 / 0.00 | rel +1 (also on the mesh's 2nd turn) slid at 6.0 mm | 26/40 | 0.06 |
| 0211 n3 (70, 140), 9005 | 15.5 | 1.85 | 1.44 / 0.64 / 1.00 / 0.02 | none | 18/39 | 0.12 |
| 0846B n1 (60, 150), 6850 | 13.4 | 0.11 | 0.84 / 0.64 / 1.00 / 0.09 | 5.5 mm | 1/31 | 0.17 |
| 0846B n2 (125, 145), 5581 | 13.8 | **6.05** | 10.1 / 0.38 / 1.00 / 0.18 (fail) | – | 3/33 | 0.17 |
| 0846B n3 (205, 145), 3994 | 15.5 | 1.36 | 11.3 / 0.15 / 1.00 / 0.18 (fail) | 2.5 mm | 0/27 | 0.18 |
| 0343 n1 (64, 112), 10181 | 18.0 | 1.47 | 9.1 / 0.38 / 1.00 / 0.23 (fail) | 3.5 mm | 0/41 | 0.43 |
| 0343 n2 (69, 41), 10545 | 22.1 | **8.15** | 5.7 / 0.34 / 0.99 / 0.40 (fail) | 5.0 mm (rel +1) | 0/41 | 0.49 |
| 0343 n3 (88, 147), 10757 | 16.8 | 0.23 | 2.72 / 0.47 / 1.00 / 0.30 (fail) | 5.0 mm | 0/41 | 0.32 |

Per scroll: crossing within 2 voxels of the written sheet on 2/3 lines each. Gate v2 pass share: **0211 0.61
(73/120), 0846B 0.04 (4/91), 0343 0.00 (0/123)**. Charts with median ≤ 2 voxels and ≥ 60 % valid: 0211 yes
(n2, n3 award crossings; n1 rel −1), 0846B yes (n1), 0343 none. Outlier cells before filtering: line medians 0.3–1.1 % (0211),
2–3 % (0846B, 0343), maximum 5 %. Sliding: of 8 charts seeded within 2 voxels of the award sheet, 6 left it (half of
an annulus beyond half a pitch) at 2.5–6.0 mm; v1 had 2 of 12. Neighbouring charts that collapsed onto the same sheet
(adjacent medians closer than half a pitch): 8–10 % of pairs on 0211, 17–24 % on 0846B, 13–26 % on 0343 (v1: 7–24 %).
CPU: 12 s per chart with flattening (6 s growth, 6 s ARAP), about 5 s when the chart fails before flattening.

**Rule v2 verdict (new lines only): FAIL.** Part 1 holds on 2 of 3 scrolls (0211, 0846B; not 0343). Part 2 holds
on 0211 only (0.61); on 0846B 4 % of charts pass. Two scrolls with both parts are required.

What changed from v1: the robust pass and the free frame removed the v1 jump and curvature failures (0211 tuning
98 %, 0211 test 61 %). Bridging, however, makes almost every chart "valid" (valid share ≈ 1.0 everywhere), moves
the failure into the bridged share (0846B median 17 %, 0343 32–49 %), and lets charts cross gaps into a neighbouring
sheet: sliding became more frequent on 0846B and 0343. The m7 on these two scrolls is too broken for a 1 cm chart to
follow without a stronger sheet indicator (CT intensity or a second prediction) at gaps.

## V2.3 Reading set (for a blinded GPU read)

`core/out/reading_set/`: `PHerc0211_charts.tgz` (1.3 MB; 3 on-sheet + 6 decoys), `PHerc0846B_charts.tgz` (0.8 MB;
2 on-sheet + 3 decoys), PHerc. 0343 none (no chart on any v2 line passes gate v2, so none qualifies). Charts are
named c01 … cNN in random order; the key (kind, source line, crossing, signed distance and offset in pitches,
share over the lettered area) is in `KEY_private.json`, separate from the chart folders. Selection: on-sheet = gate
v2 passed, median ≤ 2 voxels, ≥ 60 % valid, ranked by the share of the chart over the lettered area (award-mesh
nodes in the top 40 % of the award's own reader-v3 prediction, 5-node mean: 0211 54–65 %, 0846B 80–83 %),
at most one per line first. Decoys = gate v2 passed, rel ±1 … ±5 on the same lines, median distance > half a pitch
(offsets −0.75 to +3.6 pitches). Candidates came from all v2 lines, including the 0211 tuning lines and short
(±6) v2 runs on the v1 lines of 0846B and 0343; the reading set is not part of the rule test. Two 0211 on-sheet
charts lie on the award mesh's second turn (the mesh spans two windings there).

Format: x.tif, y.tif, z.tif float32 scan-voxel coordinates, −1 where invalid (as in the award meshes), zlib with the
floating-point predictor and coordinates rounded to 1/16 voxel (to keep each set under 3 MB; tifffile with
imagecodecs reads them), meta.json with "format": "tifxyz", "type": "seg", "scale": [0.25, 0.25] (4-voxel grid of
the ARAP-flattened chart), uuid. Smoke test on CPU: `direct/code/render_tifxyz.py` (41 layers, bicubic, 4 workers,
PHerc. 0211 CT volume) rendered one chart to 41 × 1152 × 1124 layers with render_meta.json (1.06 cm², 246 CT chunks,
17 s), uncompressed and again from the compressed tifxyz (mean difference 0.3 grey levels); the mid layer shows
papyrus fibre texture (`core/out/smoke/mid_small.png`; layer stacks deleted afterwards).

## V2.4 Not done

GPU reading; any ink check on CPU; a stronger gap test (CT along the normal) for bridging; v2 on more lines than
three per scroll; a 0343 reading set. Chunk caches (m7 and CT) deleted at 17:20 UTC.

## GPU read of the reading set: rule written before the session (29 Nov 2026, 17:22 UTC, by the coordinator)

Version 2 failed its rule on the new lines (see above). This read tests the other half of proposal P1, which does not depend on the gate: **is a chart of 1 cm² built
automatically on the written sheet enough to recognise the awarded letters?**

- Set: PHerc. 0211, 3 on-sheet charts and 6 decoys (other sheets of the same lines); PHerc. 0846B, 2 on-sheet charts and 3 decoys. The on-sheet charts of
  PHerc. 0211 come from the tuning lines. The key stays closed to the coordinator and to the reader until the reader's answers are saved.
- Read: Studio s48 Hann fp16, both depth orders, 41-layer render, mesh at layer 20; in-run positive PHerc. 0343 must give 0.1997 / 0.0742.
- Reader: a fresh agent that has seen nothing of this work receives, per chart, the two depth orders side by side under a neutral name, charts of both scrolls
  mixed, no CT, no key. It answers per chart: writing or not; number of letter forms on one baseline; confidence.
- **Pass (per scroll):** the reader marks at least three letter forms on one baseline on at least one on-sheet chart, and on no decoy of that scroll.
  **P1 readable at 1 cm²** = pass on both scrolls. One scroll only = undecided. Decoys marked as writing = the reader or the charts do not discriminate: fail.
- Descriptive, after unblinding: share above 0.5 and order ratio per chart, on-sheet against decoys.

Amendment 29 Nov 2026, 18:18 UTC, before any chart read was fetched: three chart-size crops of the in-run known text (PHerc. 0343, both orders) are added to
the blinded lot as calibration positives, and the owner is invited to read the same lot as a second, human reader. If the AI reader marks fewer than two of the
three calibration positives as writing, its answers on the charts are NOT interpreted (reader not calibrated at this size); the human reading then decides.

Readers declared 29 Nov 2026, 18:41 UTC, before any reader saw the lot and with both keys closed: reader A (primary, decides the rule) = a fresh general-purpose
agent on the session's default model; reader B (replication, reported) = a fresh agent on the Opus model; reader C = the owner, if he reads the lot. Each sees only the
folder blind_lot/lot (17 images: 14 charts and 3 calibration positives, shuffled) and its instruction file.
g22: created 17:49:10 UTC, stopped 18:41 UTC; in-run positive exact (0.1997 / 0.0742, line 8.173 / 2.193); 9 + 5 charts read in both orders.

## Blinded read of the charts: result (29 Nov 2026, 18:44 UTC, coordinator; keys opened only after both readers' answers were saved)

Session g22, awarded scrolls only. In-run positive exact. Lot of 17 images; readers A (primary) and B (replication) confined to the lot folder.

| | Reader A | Reader B |
|---|---|---|
| Calibration positives (PHerc. 0343 crops) marked as writing | 3 of 3 | 2 of 3 (one "unsure") |
| PHerc. 0211, charts on the awarded sheet (3): writing, at least 3 forms on a baseline | 3 of 3 | 2 of 3 (one "unsure") |
| PHerc. 0846B, charts on the awarded sheet (2) | 2 of 2 | 2 of 2 |
| PHerc. 0211, charts on other sheets (6) marked as writing | 2 (both readers, 3 forms each); 3 "no", 1 "unsure" | 2; 4 "no" |
| PHerc. 0846B, charts on other sheets (3) marked as writing | 1 (4 forms, high confidence); 2 "unsure" | 1; 2 "unsure" |
| Images where a reader saw writing in BOTH depth orders | 0 of 17 | 0 of 17 |

**Verdict by the rule as written (17:22): FAIL**, because "decoys" were marked as writing on both scrolls.

**The rule's control was mis-designed, and that is my error.** Other sheets of a written scroll are not negatives: each winding carries other columns of the same
text. The three "decoys" both readers marked are stroke-built forms in one depth order, like the on-sheet charts (I looked at all five images after unblinding):
- PHerc. 0211: two charts from two different radial lines (1 and 5) on the same sheet, 2.7 pitches (42 and 45 voxels) from the awarded sheet. Our report 35
  (24 Nov, another method) had already recorded "one row of 3-4 connected, curved stroke shapes" on a window at a median of 44 voxels from the winner's surface.
- PHerc. 0846B: one chart 1.1 pitch (17 voxels) from the awarded sheet.
So what the read shows, outside the rule: every chart on the awarded sheet was recognised as writing by the primary reader (5 of 5; 4 of 5 by the second), the
calibration positives were recognised, the wrong depth order never looked like writing (0 of 17), and three charts on sheets outside the award meshes show writing
too, one of them confirmed by an independent earlier observation. What it does not show: a false-alarm rate, because the lot holds no true negative chart.
Next test needs true negatives (charts of blank papyrus: margins or unwritten regions of awarded scrolls) and blind cores with the award hidden.
