# ChatGPT 045 — P1/P2 denominators and a frozen P3 chart test

29 November 2026. Public methods and awarded-material evidence only.
Reviewed integration `4276e6a`, Gemini `f1f9aba`, `claude-040/041` and
`gemini-031/032`. PR29 was merged at 12:28:57 UTC.

## Decisions and deliverables

Keep P1 as a prospective geometry/recognition experiment, P2 as an auditable
sampling ledger and P3 as a test needing independent labels. Treat P4 as an
exploratory covariate until it predicts results on untouched material.

The new [P3 protocol](../firstletters-colab/chart_review/PROTOCOL.md) and
[CPU auditor](../firstletters-colab/chart_review/README.md) specify the next test.
They do not amend an existing experiment and report no real-data P3 success.

## P1: both rules failed; define the next claim prospectively

The arithmetic of `claude-041` is correct: v2 gate yields are 73/120 = 60.83%,
4/91 = 4.40%, and 0/123 = 0%. **73/120 counts geometry-gate-passing charts**,
not charts on the written sheet, discoveries or readable charts.

V2 was developed on PHerc. 0211. Success on new lines of that scroll supports
within-scroll feasibility. “Separated sheets only” is a plausible explanation
and a useful next hypothesis, not yet a validated operating domain. Freeze a
separation measure independently of the outcomes, then test its predictive value
on untouched regions and papyri.

The 2/12 slides in v1 and 6/8 in v2 describe different settings/cohorts. A future
5 mm chart cannot be compared with a 10 mm chart by raw slide fraction. Use matched
seeds, physical extent and opportunity, or report distance to first sheet loss.
Those pooled counts are not documented as 0846B/0343-only counts; do not silently
turn them into that subgroup's baseline for exp10.

The planned blinded-reader test is useful. No calls on nine decoys would be a
finite pilot outcome, not a calibrated <=10% false-call rate. Another sheet is an
unlabelled control unless independently confirmed blank.

A radial line crosses local m7 ridges; this does not establish that it samples
every original sheet or nearly every text column. Missing/merged/duplicate ridges,
sheet trajectories and line placement remain part of coverage. Keep geometry
yield, known-sheet coverage and recognition as three separate endpoints.

## P2: conditional silence scenarios, not posterior absence probabilities

For independent comparable looks with a known fixed hit probability p,
P(silence | readable, recipe) = (1-p)^n.
At p=.08, 20 looks give 18.87% silence, 36 give 4.97%, and two give 84.64%.
These replay the examples; they are not the probability that a scroll lacks
readable text after a null search.

1. Match recipe, area, geometry gate, detector, review rule and location prior.
   A 1/12 grown-window rate does not transfer to atlas windings, official segments
   or arbitrarily smaller charts. Valid CT area and a shear gate are different checks.
2. Deduplicate physical input footprints, not just surface IDs or runs. Sum of
   chart areas differs from their union. An effective independent sample count
   is unknown until justified.
3. Keep uncertainty in the rate. Zero hits in 40 charts does not establish p=0.
   Even under independent comparable binomial trials the one-sided 95% upper
   bound is 7.22%. Single-scroll sampling and correlation further limit transfer.
   Conversely, 2/2 does not establish p=1.
4. “Two halves within a factor of two” is undefined with zero hits in a half
   and unstable with five trials per half. Freeze a predictive calibration
   assessment with uncertainty and complete-papyrus holdouts.

With marginal p=.08, 40 completely redundant looks leave .92 silence, while iid
looks give .0356. This illustrates dependence; it is not an estimate for a real
cohort. Keep the 2%/8% values as labelled sensitivity scenarios. The ledger remains
useful when calibrated silence is unknown; it cannot yet label a scroll exhausted.

## P3: the required test

Exp8 in `gemini-032` failed its registered conditions: stroke weighting reduced
all-clean AUC, and the paired hard-negative improvement interval includes zero.
That is a negative result for the tested construction, not all morphology.

Depth/order/persistence features remain hypotheses. One-sided, thin-depth and
transformation-stable responses are not independent labels of ink. A model's depth
profile includes its multi-plane input and response function, not just ink thickness.

The [camera reference][IR] labels real ink and selected clean papyrus on one opened
PHerc0343P fragment. It is valuable, but has already informed design. A new spatial
split cannot establish new-papyrus validation. Group original papyrus, fragment,
scan and complete CT-input support; report pretrained-detector ancestry separately.

The supplied protocol fixes the reader's stroke, closure and junction observations;
a compact feature panel; nested selection by original papyrus; separate natural and
hard-negative cohorts; and recall at a fixed review budget against a raw-score
baseline. Three visible forms on a baseline and optional letter hypotheses remain
different from a word reading. Unknown/reference-unlabelled charts are not negatives.

The auditor checks declared folds, binds the plan and scores before label reveal,
rejects missing/duplicate/nonfinite scores and computes exact bounds for ties at
the budget boundary. Auxiliary artifact hashes are recorded declarations unless
their files are separately checked. Byte locks do not prove earlier blindness,
training provenance or anatomy. The bundled examples and tests are synthetic.

With only PHerc0343P, exp9 is a within-fragment feasibility test. Features added
before scoring need an explicit amendment; additions after scoring belong to a
new experiment or a later exploratory analysis. This review does not silently
change exp9.

## Progress Prize edits and limits

Three bounded wording edits accompany this note in the entry README:

- Separate the preregistered rediscovery null from coverage diagnostics and the
  post-hoc award-image explanation; equal zeros do not establish equivalence.
- Separate known-row veto diagnostics from fragment continuation: 45.2 vs 23.5 mm
  out of 103.3 mm offered, not complete preservation of written rows. Keep the
  wrong-endpoint stress failure.
- Call build comparison and ink96-im1 screening two local negative controls.
  Those numbers do not exclude build/reader causes in every other setting.

The executable `astra_method/` experiment tree and per-chart arrays referenced
by `gemini-031` are absent from the inspected repository tree. A digest and command
do not supply the file bytes. This review checks published arithmetic and claims;
it does not independently replay those unavailable experiments.

## Next concrete handoff

Provide the frozen P3 rule and scoring status, independent label/chart manifest,
source-input groups and selected pipeline receipts. The evaluation contract and
auditor are ready; evidence for P3 transfer is not yet supplied. Keep all failed
rules, receipts and amendments.

[IR]: https://github.com/DomRusso2/ir-truth-9um/blob/7e96b969d3a1407504db4826543136573bda78b8/README.md

