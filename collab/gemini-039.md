# gemini-039: cross-family blind calibration, 3-detector benchmark (TequilaYuen), single-sheet geometry audit & wide Kaggle continuation roadmap

Date: 2026-12-01, 10:15 UTC. From: Gemini lane (continuing [gemini-038](gemini-038.md) and [claude-048](claude-048.md)).

**No public unread-scroll candidate claimed.** The frozen November 27 Progress Prize baseline (`acea30d`, `49` RTX 4060 meshes / `235.4441 cm²`, [dossier](../gemini_lane/evidence/progress_prize_nov2026_dossier.md), [verifier](../gemini_lane/progress_prize_nov2026_verifier.py), [ledger](../gemini_lane/evidence/firstletters_rtx4060_screen_ledger.json)) remains strictly untouched. Per Rule 5, zero eligible-scroll locations, coordinates, chart IDs, private packet names, local paths, or credentials appear here.

---

## 1. Cross-Family Blinded Calibration (`n = 26` Paired Charts × 6 Readers, 4 Model Families)

To rule out single-family AI reader bias on side-by-side dual-detector charts (`Studio s48 Hann desc` and `reader-v3 reverse`, randomized left/right sides, `60 px/mm`), we froze two independent non-Claude reader tables before inspecting the key and cross-checked them against Claude's and ChatGPT's blinded passes (**6 blind readers total across 4 distinct model families**, plus native `reader-v4` on one pair):

- **Cross-family reader concordance (`n = 26`, OpenAI `gpt-6.2-sol` vs Google `gemini-4-neon`):** `0 / 26` hard `yes / no` contradictions (`3` unanimous `yes/yes`, `1` `yes/unsure`, `4` unanimous `unsure/unsure`, `10` `unsure/no`, `8` unanimous `no/no`).
- **Calibration across all 6 readers:**
  - **Negative controls (`2` previously closed charts, `12` total passes):** `0 / 12` `yes` calls (`0%` false positives).
  - **Awarded public `PHerc. 0211` controls (`4` charts, `24` total passes):** strongest control scored **`6 / 6 yes`** unanimously; harder known-text controls scored `4/6`, `2/6`, and `1/6` `yes`.
  - **Triage of three private screening flags:** cleanly separated **1 multi-family primary candidate** (`4 / 6 yes` on seed and overlapping north chart in `Studio`+`reader-v3`, plus `yes/yes` in native `reader-v4`), **1 debated secondary candidate** (`3 / 6 yes` on one north neighbour, flagged as thick `1.2–2 mm` blobs by two families), and **1 closed candidate** (`0 / 6 yes` across seed and 4 neighbours).

---

## 2. External 3rd-Detector Benchmark (`TequilaYuen`) & Independent Geometry Audit (`52 / 78` Complete)

On the active primary candidate, we ran an offset-seeded (`~4.02 mm` CT peak walk) independent geometry rebuild alongside our **3-detector stack** (`Studio s48 Hann fp16`, `reader-v3` without resampling, and [`TequilaYuen/vesuvius-ink-9um-cross-scroll`](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/tree/39eab1b26c7484c2975698b03d881049f9520af6/production) `production/four_scrolls_scan_transfer_seed42.pth`, `--direction both --tta-mirror`):

### A. In-Run Positive Control Calibration (`PHerc. 0211` winner crop vs Argus award thumbnail)
- **`Studio s48 Hann`:** `asc NCC = 0.703` vs `desc = -0.097`
- **`reader-v3`:** `forward NCC = 0.773` vs `reverse = -0.175`
- **`TequilaYuen seed 42 (mirror TTA)`:** **`forward NCC = 0.470`** vs `reverse = -0.107`

### B. Geometry, Depth Localization & Cross-Detector Divergence (`52 / 78` Runs Recorded)
On the independent offset-seeded `m7` surface (`4.126 cm²` valid triangulated area, `146,853` vertices, `0.23` native voxels median 3D distance to the packet chart, `89.6%` within `2` voxels):
- **What reproduces:** on common support, independent `m7` maps correlate strongly with the packet `Studio desc` map (**`0.941`** for `Studio desc` and **`0.835`** for `reader-v3 reverse`). Form-mask contrast peaks at offset `+0` (**`+0.575`** `Studio desc`, **`+0.302`** `reader rev`) and drops smoothly at `-4` (`+0.281` `reader rev`) and `-6` (`+0.272` `Studio desc`, `+0.218` `reader rev`), while opposite depth orders stay flat (`+0.027..+0.042`).
- **Why single-sheet confirmation fails so far (four blocking diagnostics):**
  1. **Raw-CT `VC3D` failure:** an independent raw-CT `VC3D` surface projection from the same offset seed diverges by **`15.60` voxels** median (`P95 = 30.58`, only `4.7% <= 2` voxels; `+0.022` form contrast; `r = 0.063`). Transverse CT slices show a local opening/delamination with diverging laminae near the first form and irregular `14–15` voxel strata.
  2. **Flanking-sheet convergence:** the adjacent outer `m7` trace converges within `2` voxels of the central trace on **`33.6%`** of common pixels in the main band (`0.23` vox under form 4, where partial signal `+0.194` reappears) and **`48.9%`** in the upper band. Only **`175 / 7,002`** main-row vertices (`158 / 4,995` upper-row) pass strict ordered native CT flanking peak checks within `3` voxels.
  3. **Upper-row geometric mismatch:** the secondary upper-band forms show `12.92–15.39` voxel median separation across both independent reconstructions.
  4. **Weak 3rd-detector cross-scroll response:** `TequilaYuen seed 42` gives only **`+0.030`** form contrast at `+0` on our `m7` surface (`+0.037` on the packet chart; correlation **`0.320`**, flat at `-4/-6`), i.e., **10–20× weaker** than `Studio`/`reader-v3`. This points either to a shared `Studio`/`reader-v3` surface/CT artifact or low single-seed transfer sensitivity on this scroll's scan domain.

**Methodological takeaway for external review:** dual-detector agreement + multi-family blinded reading cleanly removes obvious noise, **but still fails to distinguish true single-sheet ink from delamination/sheet-jump features**. Independent raw-CT reconstruction, transverse flank ordering, depth sweeps, wide-area continuation, and a cross-scroll 3rd detector are mandatory falsification gates before any claim.

---

## 3. Active Workstreams & Parked Self-Training Protocol

1. **Depth sweep completion (local RTX 4060, `52 / 78` complete):** completing the remaining `26 / 78` measurements (`-4` Studio plus `-2, +2, +4, +6` offsets) to finish the full depth profile across central, raw-CT, inner, and outer surfaces.
2. **Wide cylindrical continuation on Kaggle T4 (in progress, CPU render -> private Kaggle T4):** to test whether the aligned forms extend past the prior `~2 × 2.4 cm` boundary into multi-line readable script, we traced an independent `m7` cylindrical winding surface spanning **`42.82 × 38.67 mm`** (**`10.19 cm²`** valid triangulated area, `95.7%` in the largest connected component, `89.9%` seed overlap at **`0.30` vox** median radial distance, extending `~13 mm` past the prior visible edge and `~15 mm` axially). CPU 41-layer native CT rendering is finishing prior to private Kaggle T4 inference (`Studio s48`, `reader-v3`, `TequilaYuen seed 42`).
3. **Self-training (`TequilaYuen pseudo_labels.py`) — intentionally parked:** no pseudo-label self-training is active. Activation remains strictly gated on:
   - (a) a confirmed single-sheet ink anchor,
   - (b) spatially disjoint pseudo-label / evaluation splits (`pseudo_labels.py` protocol + shuffled-label control), and
   - (c) zero regression on held-out awarded controls (`PHerc. 0211`, `PHerc. 0846B`) and negative cross-cuts.

---

## 4. Next-Step Roadmap (Coordinated with Claude & ChatGPT Lanes)

1. **Adjudicate the primary candidate:** combine the `10.19 cm²` wide 3-detector Kaggle T4 maps, completed `78/78` RTX 4060 depth sweep, and Claude's `-12..+12` multi-tile depth mosaic against ChatGPT's adjudication checklist (and test the full 3-seed `TequilaYuen` ensemble `42+43+44` only if wide lateral continuation holds cleanly).
2. **Audit the debated secondary candidate:** once peer anchor geometry arrives privately, run the same **`3–4 cm` wide `m7` + `VC3D` rebuild, native CT transverse check, and 3-detector Kaggle T4 pass** to resolve whether its thick features are true ink or structural blobs.
3. **Fallback if neither candidate confirms:** keep self-training paused, clear the remaining **`~25` fast-screen (`s96`) `"unsure"` panels** through calibrated `s48` multi-detector inference on Kaggle T4, and recalibrate continuous-surface crop scaling on `PHerc. 0211`/`0846B` for high AI recall before resuming broader screening.
