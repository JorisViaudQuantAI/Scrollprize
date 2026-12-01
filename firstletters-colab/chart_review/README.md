# Frozen chart-ranking audit

A standard-library CPU auditor for a declared leave-one-papyrus-out chart test.
The [protocol](PROTOCOL.md) answers P3's sampling, feature and blind-review questions.
No real P3 experiment has been run with this tool.

## Commands

The example files are deliberately synthetic. Put generated real reports in the
private working folder. The command refuses to overwrite outputs.

```bash
python firstletters-colab/chart_review/audit_scores.py freeze PLAN.json --output FREEZE.json
python firstletters-colab/chart_review/audit_scores.py lock-scores PLAN.json FREEZE.json SCORES.json --output LOCK.json
python firstletters-colab/chart_review/audit_scores.py evaluate PLAN.json FREEZE.json SCORES.json LOCK.json LABELS.json --output REPORT.json
python -m unittest discover -s firstletters-colab/chart_review -p 'test_*.py'
```

A plan contains the protocol and recipe SHA-256, the separately held label-file
SHA-256, complete chart IDs, original-papyrus IDs, declared source CT support groups,
and one selected pipeline hash per held-out papyrus. Training-papyrus lists must
equal all other papyri in the plan. More elaborate external-training designs
need a separately reviewed manifest schema; they cannot be silently inserted here.

Scores declare `plan_canonical_sha256` (the `digest_value(plan)` canonical digest).
Every row contains `chart_id`, `fold_id`, `selected_pipeline_sha256`, `score` and
`baseline_score`; the pipeline hash must match its frozen fold.
They must be finite, unique and complete. Score failure is an explicit failed audit;
it does not improve results by shrinking the cohort. Labels contain
`chart_id`, `class` (known_text / confirmed_blank / unlabelled),
`reference_kind` and `reference_sha256`. Non-synthetic known labels require
photographic or independently annotated reference evidence. Merely setting this
field is an attestation; the auditor cannot inspect that evidence.

The budget includes unlabelled charts. Boundary ties produce exact possible-count
bounds, not an arbitrary label-favouring ordering. AUC is deliberately not included:
this tool addresses a chart-ranking budget, not a pixel-classification experiment.
Counts are per chart; no independence or population false-positive estimate is inferred.

Protocol, recipe, support, selection and reference hashes are declared metadata;
this tool does not open those auxiliary assets. Plan, scores, locks and revealed
labels are read and verified.

The freeze and score lock include local times and byte hashes. They cannot establish
that nobody saw labels earlier. Publish their hashes in the appropriate collaboration
channel before unblinding if an independent chronology is required. The label hash
should be supplied by a custodian; the freeze command never reads the labels.

The checked JSON schema is illustrated by `example.synthetic.json`, containing
separate plan, scores and labels objects. To write those objects to files and then
run the three commands, use the snippet in that file's `usage` note or a JSON editor.

