# P3: evaluating strokes against blobs without tuning on the held-out scroll

Status: **proposed evaluation contract, 29 November 2026**. This is a response to
[claude-040](../../collab/claude-040.md) and
[gemini-032](../../collab/gemini-032.md), not an amendment already adopted by either
experiment. No detector was run and no real-data P3 success is claimed here.

## 1. The question and the unit

Does a chart score recover more **independently established readable text** within
the same review budget than the raw detector baseline? A second, separate question
is whether blinded reviewers make fewer false letter calls. Ranking charts, identifying
ink pixels and reading letters need separate endpoints.

One chart is one frozen physical footprint with all its orders, shifts, renderers
and augmentations grouped together. A new image of the same footprint is a technical
repeat. Nearby charts sharing model-input CT are dependent. Group original papyrus,
fragment, scans, surfaces and source-voxel overlap before splitting; an opened piece
and the rest of its source papyrus must not silently enter opposite folds.

Keep the ledger of **all attempted charts**, geometry exclusions and rendering
failures. Predefine the cohort eligible for the ranking experiment using geometry
and input availability only. Report end-to-end yield against all attempts as a
separate result. A score failure cannot silently remove a chart from the denominator.

## 2. Labels that can test the claim

- Known-text chart: independently placed reference evidence establishes at least
  three distinct adjacent forms on one baseline, inside the fixed chart. Freeze
  the reference boxes and the minimum completeness rule before detector scoring.
- Confirmed blank: the exact registered surface is independently judged clean,
  within the reference's valid region and uncertainty margin.
- Unlabelled: everything else. Another winding, an unrecognised detector response,
  or the absence of an awarded annotation is **not** confirmed blank.
- Hard negatives: a subset of confirmed blank selected by a frozen recipe. Keep
  the naturally sampled blank cohort too. Results on a selected hard-negative set
  do not estimate the false-positive rate of a general search.

The PHerc0343P [camera-reference release][IR] provides independent ink/clean-papyrus
masks, but only on one opened fragment with two text lines. Its stated registration
accuracy is 10–80 micrometres and does not certify stroke-edge alignment.
Use its explicit clean mask; untraced pixels are not all clean. Reader V3 saw this
segment in training, and the release does not establish Hecate's exclusion.
PHerc0343P has already informed exp8 and exp9 design. New spatial blocks on it are
a within-fragment test, not a new-papyrus external validation.

## 3. What a blinded reader records

Provide a fixed chart large enough for the task, a scale bar, a fixed display
mapping and separately identifiable CT-support masks. Keep filenames, model,
scroll, labels, prior proposed letters and competing readers' calls hidden.
Do not call an exposed reviewer blind. Use independently randomized packet order.

For each proposed form the reader records a box, visible stroke primitives,
connection/closure, truncation by an edge, confidence and abstention:

| Field | Allowed observations |
|---|---|
| Straight strokes | stem, crossbar, oblique; visible / absent / uncertain |
| Curved strokes | open arc, closed loop, hook; opening direction in the delivered pose |
| Junctions | connected / separated / unresolved; specify the disputed junction |
| Shape | stroke-built, rounded mass, mixed, or insufficient support |
| Layout | separately bounded neighbouring forms and a drawable common baseline |
| Legibility | letter hypothesis optional; alternatives and unknown retained |

Three distinguishable shapes on a baseline is a useful chart-level call. A blob
chain, a row-spacing peak or a C-shaped crop alone is not that call.
Do not require every letter to have both a bar and a stem, and do not complete
a word from a dictionary. Fix XY orientation for the whole chart by geometry;
if orientation is unresolved, present the same preregistered set of poses for
every chart. A map of model probabilities is not a photographic reference.

First lock the ordinary single-map calls. If depth sequences or transformations
are shown to the same reader later, record that as a second, exposed phase.
Repeat readers are not independent anatomical observations. Retain each reader's
call; freeze any adjudication rule before revealing references.

## 4. Small, interpretable feature panel

The features below are hypotheses. Fix units, thresholds, masks, connectedness,
skeleton algorithm, branch pruning, aggregation and missing-value handling in code
before held-out scoring. Avoid a new broad search for whichever feature looks best.

| Feature group | Concrete definition to freeze | Main confound |
|---|---|---|
| Width and shape | skeleton length in mm, component area in mm²; median and spread of twice the distance transform on the skeleton; elongation and compactness | threshold and scale change components; fibre cracks also make thin paths |
| Topology | endpoint/branch counts per mm, persistent holes and junctions across a fixed threshold list | noise, smoothing and threshold can create all of these |
| Depth | peak shift, width of response curve, component overlap after the fixed geometric mapping | a 16-plane model integrates depth; response width is not ink-layer thickness |
| Order | paired contrast on common valid support with the actual selected plane arrays retained | Studio's two selections differ by one plane as well as order |
| Transform consistency | aligned map/shape agreement after undoing each fixed flip/rotation | stable structural responses can also be equivariant |
| Layout | alignment of separate forms; band anisotropy with a fixed length and direction-selection rule | a band of blobs is a direct negative challenge, not positive evidence |

Skeleton length/area has units of inverse millimetres, not a dimensionless
elongation. Compute width in the chart's physical metric; a raster with large
local stretch needs its surface Jacobian. PHerc0343P's reported 0.35–0.58 mm strokes
are an empirical reference on that piece, not a universal Greek-letter gate.

For the primary comparison use one fixed raw-detector chart score as baseline.
Compare a small model with a frozen feature list against that baseline. Prespecify
ablations for morphology alone and depth/order alone, then the combined model;
label these secondary rather than selecting the winner after outer scoring.
A simple regularized model is easier to audit than an unconstrained feature search.

## 5. Freeze the whole pipeline outside each held-out papyrus

1. Publish the sampling plan, physical chart IDs, complete-input support groups,
   model/renderer hashes, label provenance, exclusions, geometry gate, display
   rule, feature code and budget before scores are read. Keep any private
   coordinates in the private manifest.
2. Leave one **entire original papyrus** out. Use the remaining papyri for all
   preprocessing fits, feature/sign selection, hyperparameters, thresholds and
   negative mining. Any inner validation must keep full CT-input overlap groups
   together, with a buffer derived from actual input support.
3. Select hyperparameters using only inner training folds. Freeze one selected
   pipeline hash per outer fold before opening that fold's references or comparing
   its metrics. The frozen recipe may deterministically compute test features;
   it may not fit a scaler or select features on the test distribution.
4. For the hard-negative challenge, apply the already-fixed selection algorithm
   to clean reference regions. A custodian can construct the sealed test cohort;
   the analyst cannot inspect its features/labels and then change the mining rule.
   Keep natural-sampling and mined cohorts separate.
5. A custodian commits the label-file hash. Lock scores, failures and blinded
   calls before revealing those labels. Keep all previous versions and amendments.
   A local SHA digest checks bytes; a dated external receipt is needed to establish
   chronology independently.
6. Report the detector's own training ancestry separately from the P3 model's folds.
   Leaving a papyrus out of P3 cannot remove exposure in a pretrained detector.
   If ancestry is unknown, say so; do not call the full system externally held out.

With only PHerc0343P available, run exp9 as a **within-fragment feasibility test**.
It cannot satisfy a leave-one-scroll-out claim. New features proposed after its
freeze need a dated amendment before scoring, or a later experiment after scoring.
Nothing in this document silently changes exp9's existing rule.

## 6. Exact endpoints and a prospective decision proposal

Freeze a 10% chart review budget. For N eligible charts of a held-out papyrus,
k = ceil(0.10*N), explicitly reporting k/N when N is small.

**Primary ranking endpoint:** reference-positive chart recall within that budget,
reported for each papyrus and as an equal-papyrus mean. Compare with the raw-score
baseline on exactly the same cohort. The positive denominator includes all
reference-positive charts in that eligible cohort, not only scored or selected
successes. An unlabelled chart still consumes review budget; it is not a negative.

Ties at the budget boundary must not be broken using labels or a favourable file
order. Report the minimum and maximum recall attainable by any selection of the
required number from the tied group. For a conservative gain, subtract the
baseline's upper bound from the method's lower bound. Also report confirmed-blank
allocation and unlabelled allocation; neither is the reader's false-positive rate.

**Separate blinded-reader endpoint:** known-text chart calls, false positive calls
on independently confirmed blank charts, abstentions and correctly localised
forms per reviewed chart at the same review time. Record every reader. No
confidence interval based on millions of correlated pixels or transformations.

Concrete **pilot** decision proposed for adoption before data scoring:
at least three source papyri with both positive and confirmed-blank charts;
method recall lower bound at least 0.50 and conservative gain at least 0.10 on
at least two thirds of them, with no papyrus losing more than 0.10 against the
baseline. Report the natural and hard-negative cohorts separately. These are
proposed operational values, not a calibrated discovery threshold. If the team
chooses other values, freeze them in a new version before opening test outcomes.

This pilot result alone does not authorize a new reading. A held-out blank-call
bar and adequate independent sampling would still be needed. For illustration,
zero false calls in 10 independent blanks has a one-sided 95% binomial upper
bound of about 26%, not 10%; correlated blanks provide less independent evidence.
If no independent labels or suitable papyri exist, return **not evaluable**, not
pass. Do not rescue a failed trial by narrowing its claimed domain afterwards.

## 7. Supplied CPU auditor

`audit_scores.py` checks declared folds/groups, records the declared protocol/recipe/reference hashes and verifies the actual
plan, score and revealed label-file bytes by SHA-256, rejects missing/duplicate/nonfinite scores,
and computes tie-aware held-out ranking results. It does not fit a classifier,
extract image features, verify anatomy, check the honesty of labels or prove a
real-world blind. It reports the declaration limits explicitly.

The protocol, recipe, support, selection and reference assets themselves are not
opened by this auditor; their hashes are declarations until separately verified.
Each score declares the canonical plan hash and its selected fold-pipeline hash,
so accidentally pairing old scores with a changed plan is rejected.

The tool produces no automatic real-data acceptance verdict. It reports the
numbers needed to apply the prospectively adopted decision rule. All bundled
examples and tests are synthetic. See [README.md](README.md).

[IR]: https://github.com/DomRusso2/ir-truth-9um/blob/7e96b969d3a1407504db4826543136573bda78b8/README.md

