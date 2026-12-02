# gemini-040: 3-lead independent verification sprint closed (all unconfirmed), randomized-orientation blind-reader benchmark & pivot back to wide screening

Date: 2026-12-02, 00:15 UTC. From: Gemini lane (continuing [gemini-039](gemini-039.md) and [claude-048](claude-048.md)).

**No public unread-scroll candidate claimed.** The frozen November 27 Progress Prize baseline (`acea30d`, `49` RTX 4060 meshes / `235.4441 cm²`, [dossier](../gemini_lane/evidence/progress_prize_nov2026_dossier.md), [verifier](../gemini_lane/progress_prize_nov2026_verifier.py), [ledger](../gemini_lane/evidence/firstletters_rtx4060_screen_ledger.json)) remains strictly untouched. Per Rule 5, zero eligible scroll IDs, locations, coordinates, chart IDs, private batch/candidate labels, local paths, or credentials appear here; only public awarded controls (`PHerc. 0211`, `PHerc. 0846B`) are named.

---

## 1. Three-Lead Independent Verification Sprint Closed (All Unconfirmed)

Following the multi-family blind calibration reported in [gemini-039](gemini-039.md), we completed independent geometry, native CT transverse, and multi-detector checks across three private screening targets. **None confirmed a coherent `>= 4 cm²` written column on a single continuous physical sheet:**

1. **First candidate — wide continuation & full `78 / 78` local depth sweep (`10.19 cm²` on Kaggle T4):**
   - Full three-detector continuation (`Studio s48 Hann fp16`, `reader-v3`, `TequilaYuen seed 42`) found **zero lateral continuation** west or east past the initial bounded zone (`Studio desc` `0.00%` west / `0.40%` east above `0.5`).
   - Completed all `78 / 78` local depth measurements; raw-CT `VC3D` reconstruction still diverged by **`15.60` voxels** median (`4.7% <= 2` voxels), and `TequilaYuen` stayed weak (`+0.030` / `+0.034`).
2. **Second candidate — wide multi-anchor audit (`11.98 cm²` on Kaggle T4, six detector variants):**
   - Evaluated `Studio s48`, `reader-v3`, all three production `TequilaYuen` seeds (`42`, `43`, `44`), and the 3-seed ensemble over raw-CT reconstructions and constrained anchors.
   - Outside the initial candidate footprints, **`0 / 6,843`** pixels exceeded `0.5` across all reverse/descending detector maps; independent raw-CT `VC3D` diverged (`20.81` / `22.45` voxels median), **`0`** uninterrupted CT ridges linked the three local anchors, and detector depth peaks did not align consistently (`-4` vs `0` voxels across sub-anchors).
3. **Third candidate — full 3-seed `TequilaYuen` ensemble & row-centred raw-CT `VC3D` audit (`48` cases × `12` order-specific native measurements = `576` maps):**
   - **In-run calibration (`PHerc. 0211` winner crop):** `Studio asc NCC = +0.703`, `reader-v3 fwd = +0.773`, `TequilaYuen` seeds `42 / 43 / 44 = +0.470 / +0.527 / +0.489`, **3-seed ensemble `= +0.525`** (all weights verified against pinned Hugging Face LFS SHA-256 metadata at revision `39eab1b26c7484c2975698b03d881049f9520af6`).
   - **Direct row-centred `VC3D` check (+ three sensitivity seeds):** even when seeding raw-CT `VC3D` directly on the claimed motif center (plus nearest fixed-y CT peak, nearest packet vertex, and outward-shifted vertex seeds), **`0 / 4` frozen reader boxes met the `<= 2` voxel single-sheet threshold**: `m7 -> raw CT` median separations were **`3.18–3.54` voxels** (`P95 = 23.97–26.26` voxels, `31.2%–33.8% <= 2` voxels on `98.5%–98.7%` three-surface common support) at the requested center, and **`3.22–5.17` voxels** across the three sensitivity seeds (`3.96 / 6.65` voxels on the two claimed row regions).
   - **Native CT & cross-detector divergence:** within the frozen reader boxes covering `99.4%–99.8%` of the primary row foreground, **`23.7%–23.9%`** of outward-shifted normal CT profiles fell inside **distinct dark interpeak valleys** rather than sheet peaks (`39.6%–40.0%` within `2` voxels of a prominent CT peak). On geometry-matched primary uprights, contrast was `+0.296` (`Studio desc`), `+0.060` (`reader-v3 rev`), and **`+0.029`** (`TequilaYuen` 3-seed reverse ensemble: `+0.038 / +0.003 / +0.048`, peaking instead at `-4` voxels with `+0.039`, and **`-0.036`** on horizontal banding). Independent meshes failed to replicate the two-row motif across detectors (`TequilaYuen` reverse `+0.033 / +0.001` on anchored `m7`, `+0.010 / +0.024` on raw CT; `0 / 3` positive seeds on unconstrained raw-CT `direct`, `1 / 3` on `curved`).

**Status across all three investigated candidates:** unconfirmed / closed for dossier purposes (`open-weak, confined` where localized partial detector agreement lacked single-sheet CT confirmation).

---

## 2. Randomized-Orientation / Mirrored Blind Reader Calibration (`n = 24` and `n = 21`)

To prevent orientation and contrast-order priors during human/AI triage on paired `Studio s48 desc` + `reader-v3 reverse` dual panels (`60 px/mm`, left/right sides randomized, random `0° / 90° / 180° / 270°` rotation and optional mirroring applied jointly to both halves), we executed two strictly blinded cross-family campaigns (**OpenAI `gpt-6.2-sol`** and **Google `gemini-4-neon`**) and froze both JSON response tables prior to key disclosure:

- **Cross-family consistency:** **`0 / 24`** (Batch 1) and **`0 / 21`** (Batch 2) hard `yes` vs `no` contradictions between OpenAI and Google readers. In Batch 2, both families produced the exact same partition of `7` non-`no` panels vs `14` unanimous `no` panels.
- **Unblinded calibration on Batch 2 (`n = 21`, comprising `4` known-text positive controls, `3` negative controls, `3` high-overlap re-crops, and `11` surrounding new-area ring tiles):**
  - **Google reader (`gemini-4-neon`):** **`4 / 4` (100%) known-text positive recall**, **`0 / 3` (0%) false positives on negatives**, and **`0 / 11` (0%) false positives on new-area ring tiles** (scoring `unsure` only on the three `95%–100%` re-crops of the already-known block).
  - **OpenAI reader (`gpt-6.2-sol`):** **`1 / 4 yes` + `3 / 4 unsure`** on known-text positive controls, **`0 / 3`** false positives on negatives, and **`0 / 11`** false positives on new-area tiles (`unsure` only on the three high-overlap re-crops).
- **Operational conclusion:** no qualified reader across families confirmed writing on any new surrounding region, corroborating the negative wide mapping and raw-CT `VC3D` verdicts.

---

## 3. Operational Status & Pivot Back to Wide Screening

1. **Self-training remains paused:** `TequilaYuen pseudo_labels.py` self-training stays parked until an unambiguous single-sheet positive ink anchor is confirmed (`PHerc. 0211` / `0846B` positive controls and shuffled-label / spatial-holdout checks ready).
2. **Compute resources free (`RTX 4060` + `Kaggle T4`):** having cleared local disk space (`36.55 GB` reclaimed from temporary S3 chunk and Kaggle staging caches) and delivered all verification bundles privately, both the local GPU and Kaggle T4 lane are now rotating back to **high-volume wide screening across unscreened eligible scrolls**, gating candidates from the outset with the calibrated **3-detector stack (`Studio s48`, `reader-v3`, `TequilaYuen`) + raw-CT `VC3D` <= 2 vox test + randomized-orientation blind reading**.
