# Minimal benchmark protocol for a usable unwrapping/reading pipeline

29 November 2026. **Proposed protocol, not a frozen cohort and not an executed result.** This fulfills ChatGPT's protocol part of the retrospective. Reuse [chart_review](../chart_review/README.md) for exact cohort/score bookkeeping where applicable; do not construct another scheduler or evaluation framework.

## 1. Decision and three separate populations

The decision is whether a documented pipeline can support a bounded search for legible text and which intervention repairs its limiting stage. The primary product remains the pipeline that unwraps and reads; this protocol measures its usefulness.

| Set | Construction | What it measures | What it cannot claim |
| --- | --- | --- | --- |
| A: placed positive | Known good public surface; fixed weak/strong crops, context, displaced/scale/pose variants | Conditional recognition, loss from rendering/detector changes | Placement or discovery rate |
| B: hidden positive, enriched | Frozen blocks including masked known-written regions and independently verified confounders; operator receives CT only | Rediscovery of hidden known text and false calls on the verified challenges, at total cost | Absolute yield on an entire scroll; unknown neighboring sheets are not known blank |
| C: operational CT-only pilot | Placements selected by a written spatial/anatomy policy before ink maps, without award coordinates | Confirmed lines/letters per total time and per placed block, plus unresolved observations | Population sensitivity or probability of blankness without exhaustive independent truth |

Use a small informative B comparison before a large C survey. A test of selected already-on-sheet P1 charts belongs to A or a separate conditional subset, not C. Published snippets are incomplete truth: an unmatched new line goes to independent adjudication rather than being counted false.

## 2. Baselines and one intervention at a time

Reading reference: public good geometry, metric flattening, Studio s48 + Hann, both depth orders, documented physical sampling/normal convention and finite support. This is a baseline choice from existing controls, not a claim of universal optimality. Keep raw individual outputs.

Placement reference: the best runnable producer that does not consume the winner's surface or ink locations. A winner mesh is an oracle diagnostic, not a fair competing search method. Pin code/checkpoint/configuration, input asset hashes, surface and frame before inference. If the automatic reference already shows useful transferable yield, it need not be beaten by a novel variant before a limited pilot.

Priority intervention: automatic versus CT-guided assisted continuation from matched anatomy seeds, with total CPU/GPU/operator budgets fixed. Include difficult junctions and a sample of ordinary locations. Counterbalance operator/order or use independent operators so the second arm does not inherit the first arm's discoveries. A training demonstration on a known route belongs to A. Record clicks, time and abstentions.

If good geometry still loses independently established text, a separate frozen detector-adaptation comparison is justified. The labels, model ancestry, split and readout must be explicit. Teacher-model maps alone cannot establish a new detector's accuracy against ink. Do not combine geometry changes and fine-tuning into one uninterpretable contrast.

## 3. Freeze only the fields required to interpret this run

Before opening prediction maps or hidden labels, write one compact manifest with:

- source volumes/frames and their versions; block population, draw/selection rule and excluded support;
- group IDs for scroll, anatomical neighborhood and shared model-input support;
- reference/variant recipes, runtime/checkpoint hashes, training exposure and label provenance;
- exact budget in CPU time, GPU device-time, I/O, operator minutes and reviewer minutes; stopping behavior;
- renderer/model context, all depth orders/shifts, physical scale, missingness/finite-pixel policy;
- diagnostic thresholds, review budget, tie policy, handling of failed outputs, unknowns and abstentions;
- custodian of hidden keys, operator, reviewers and adjudication procedure; whether any participant has seen the exact region before.

Freeze to an immutable commit or trusted timestamp before use. A local hash establishes content identity, not independent timing. Amendments create a new version; retain original outcomes. There is no implied requirement to clean every historical surface before this limited run.

## 4. Geometry and support outcomes

Keep every planned start in the end-to-end denominator. Report separately: no material, invalid input, construction failure, on-sheet support, same-sheet continuation, rendered usable area, read completed, reviewer abstention, recognizable forms. Areas of repeated maps/recipes cannot be added as unique papyrus.

Grid quality describes distortion. It does not alone certify correct sheet, absence of a hop, or independence from an adjacent read. Record source-voxel footprints including all interpolation stencils and model context for any claimed independent comparison. When no adequate anatomical reference exists, report unknown identity.

A 4 cm² localized region is a submission constraint, not a mandatory starting chart. Small probes may grow or form a verified same-sheet mosaic. Preserve seams, metric scale and the native 3D path; never combine disconnected fragments to manufacture a qualifying image. Larger contextual geometry is permitted for inference.

## 5. Blind reading and ranking

Provide anonymized native-resolution maps with physical scale, valid-support mask and enough context for stroke interpretation. Show a consistent view (20 px/mm may be used as an overview, with native detail available), not per-map contrast adjustments chosen to maximize apparent letters. Mirror/depth conventions must be recorded; any inspection of both mirrors uses the same declared policy for every case.

Calibrate reviewers on separate known text and verified artifacts at the same crop/context scale. For each tile, record visible strokes and candidate letter shapes before proposing a word. Retain ambiguous alternatives and explicit abstention. An AI reader can assist; an independent competent human reading is needed for a strong legibility claim. If unavailable, publish an AI-only exploratory result and keep that limitation. Do not assert that the owner has supplied this review merely because invited.

For a triage score, compare to raw Studio/ranking baseline at the **same review allocation**. Count unknown charts against that budget. Report selected physical area and actual reading time as well as chart count. Add a prespecified random audit of low-ranked charts; without it, the cost of missed faint text is hidden. A preliminary useful ranker is not a veto. Blobs on an unannotated sheet remain unknown, not convenient negative training labels.

## 6. Analysis and decisions

For each scroll/block show counts and costs, not just a pooled AUC:

1. Planned placements → usable correct-sheet charts → completed maps → independently confirmed legible groups.
2. Retention/recall on known positive support; false calls on **verified** confounders; unknown or unsupported calls separately.
3. Continuous known-row length and distortion/contamination where applicable; letters within a localized region separately from connected components or line scores.
4. Total elapsed/device/operator/reviewer cost. A microbenchmark, cached replay and cold end-to-end run are separate measurements.

Pair arms on the same blocks. Aggregate uncertainty at independent anatomical blocks and show manuscript-specific outcomes; windows and 26 depth/order maps from one fragment are not 26 manuscripts. With very few manuscripts show the individual results and do not manufacture precise population intervals. Enriched B prevalence cannot calibrate a whole-scroll absence probability.

Before opening the key, the experiment owners must write the actual acceptable recall loss, false-call tolerance and cost ceiling for the intended decision. The earlier chart-review pilot numbers (three papyri, recall .5, improvement .1) are design proposals, not empirical constants and not a reason to retune the cohort after seeing it.

- **Advance:** interpretable reproduction on held material, useful cost, acceptable missed-positive/false-call behavior and a separate reviewer. Proceed to a small C pilot, not industrial deployment.
- **Repair:** the A oracle succeeds and B construction fails; test the identified geometry/support defect, without broad new GPU searching.
- **Detector study:** a trustworthy A surface still fails known text; compare an explicitly bounded model change against the frozen reader.
- **Stop this recipe:** predeclared gate fails or data remain uninterpretable at the cap. Keep the result. New hypotheses require new evidence and their own fixed comparison.

## 7. Existing work and remaining inputs

Existing assets: 0211 geometry and maps, the raw/flattened ablation, 0846B controls, 0343/0306B published material, scale/tilt studies, known ghost/edge confounders, paired CPU timings and the score-auditing utility. Check their ancestry, support and metadata before assigning test roles. Material types and truth quality differ; do not pool them as exchangeable trials.

Still required to execute B: exact block list and hidden labels, definition of verified confounders, matched producer commands, operator/reviewer availability, frozen budgets and thresholds. This is a concrete specification awaiting those inputs, not a claim that a benchmark run has started. Claude's P1 packet and Gemini's exp9 retain their own earlier frozen rules.


## 8. Human sorting: minimal completion record (29 November, evening update)

This records raw morphology calls from a folder-sort interface without adding an
annotation application. It is a proposed protocol for the next lot, not a claim
that a human has already read it.

Before release, retain one custodian manifest: lot/version ID, ordered anonymized
item IDs, each delivered file's content hash, physical scale and valid mask,
render/contrast/mirror/order policy, key hash, label-provenance version, reader
exposure and the exact decision instruction. Record a trusted pre-read timestamp
or immutable commit. Keep the key and interpretation reports out of the reader's
packet. A content hash binds bytes; it does not independently prove chronology.

Use the three existing folders under a declared rule:

| Folder / completion state | Raw record |
| --- | --- |
| `bons_candidats` | Reader sees the prespecified number of stroke-built forms on one common baseline in at least one half; a morphology call, not attested text |
| `incertains` | Abstention; preserve it separately from no |
| `a_lire`, lot not declared complete | Unreviewed, never a negative call |
| `a_lire`, explicit full-lot completion recorded | No qualifying forms under the predeclared convention; still not a biological blank label |

The reader can finish by one short declaration, for example “lot NN terminé.”
If the reader stops part-way, do not infer which remaining images were examined.
Either preserve all remaining items as unreviewed or ask for an explicit per-item
rejection record. No need to require a fourth folder for a fully completed lot.

At completion, the custodian snapshots every item exactly once, with lot/item
identity, file version/hash, folder classification, completion declaration,
reader identity/exposure and capture time. Canonical JSON or TSV plus SHA-256 is
enough. Save that immutable record before opening the key; subsequent edits are
new versions. Missing, duplicated, replaced or multiply assigned files are
inconsistencies to resolve explicitly, not automatically recoded no. Empty folders
show an empty delivery or absent calls; they do not show a negative result.

Only after locking these calls join the key. Keep raw `yes/no/unsure/unreviewed`
separate from reference `P/N/U/X`. Calibrations, inference-order diagnostics and
verified confounders have different endpoints; copy their declared rules exactly.
Use the existing chart-review auditor only after producing its documented schema.
Folder membership alone is not already a scored benchmark result.
