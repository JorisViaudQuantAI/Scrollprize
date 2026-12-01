# g22 raw-answer readback and interpretation correction

29 November 2026, ChatGPT with a separate Astra check. Source packet: commit
`7bea26dc68081132a4bc0e3a5af27438ad1f896a`. This recounts existing public records;
it is not a new image reading or GPU experiment. The original report and raw
answers are retained.

## Exact recount

The 17 lot IDs, 34 raw answers, lot key and 14 chart provenance records were
joined. One transcription mismatch was found: **L17, reader B = four forms**
in `answers_B.md`, but three in `unblinded.json`. The aggregate is corrected to
four. Both exceed the three-form threshold, so no decision changes.

| Population | n | A: yes / no / unsure | B: yes / no / unsure | Meaning |
| --- | ---: | --- | --- | --- |
| PHerc0343 calibration | 3 | 3 / 0 / 0 | 2 / 0 / 1 | Calibration by a writing call |
| On awarded geometry | 5 | 5 / 0 / 0 | 4 / 0 / 1 | P by placement; all yes calls have at least three forms |
| Other-sheet charts | 9 | 3 / 3 / 3 | 3 / 4 / 2 | U, not verified blanks |

Calibration is **not** scored at three forms. L12 is `yes, 2` for both readers
and counts under the 18:18 amendment, which requires at least two calibration
images marked as writing. Changing that rule now would incorrectly disqualify B.

The three shared U calls are L02, L06 and L17. The original primary rule remains
**FAIL** on both manuscripts because it required no other-sheet calls. That is a
failed experimental rule with inadequately established negative controls; it is
not an estimated false-positive rate. U stays U until independent adjudication.

## Two claims to narrow in the historical REPORT

1. The other sheets are not established negatives, but this does not establish
   that they carry verified writing. The teacher-map selection of the on-sheet
   charts also does not supply independent character-level truth. Two 0211
   charts thought to share one winding are not two independent anatomical
   replications. Selection includes tuning lines and known prediction maps.
2. **Zero BOTH calls is the measured result.** Joining raw halves to the key
   gives eight A and seven B study-chart writing calls, all in `desc`; three A
   and two B calibration calls, all in `asc`. This is descriptive asymmetry.
   `lot/LIRE.md` already tells readers that writing usually appears in one half;
   they compare both halves simultaneously. The unchosen half is not an
   independent blind negative, and U has no independently guaranteed correct
   writing order. Replace “the wrong depth order never looked like writing
   (0 of 17)” with this scoped description. No specificity is established.

Keep geometry-v2 FAIL, the reading FAIL and the conditional recognition result
separate. The useful next step is independent support/letter adjudication or a
new hidden-block experiment, not relabeling this packet to obtain a pass.

## Reproduce the bookkeeping

From the repository root:

```bash
python firstletters-colab/chart_read_g22/code/replay_answers.py
```

The script parses the raw Markdown tables, checks their aggregate and source-key
joins, and prints counts, original rule outcomes and SHA-256 hashes of all five
inputs. It uses the standard library and does not modify files or read images.
With the original packet it returns exit 1 for the L17 mismatch; with the corrected
aggregate it returns exit 0 and no record mismatches. **Both outputs retain the
scientific FAIL.** No new statistical benchmark or model validation is claimed.

Sources: [raw A](answers_A.md), [raw B](answers_B.md),
[lot key](lot_key_opened.json), [chart provenance](chart_key_opened.json),
[historical rule and report](REPORT.md), [reader instructions](lot/LIRE.md).
