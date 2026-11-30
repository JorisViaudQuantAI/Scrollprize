# lot03 result — awarded PHerc. 0211, three blinded readers

Written 30 Nov 2026, 08:02 UTC. Selection and rules frozen at commit 0fe336b (`../README.md` section 2) before any render.
Readers: the project owner (human, folder sorting, completion declared), AI reader A (Opus), AI reader B (Fable).
All three records were frozen (hashes in `reader_records_sha256.txt`) before either key was opened. The tier key hash
matches the one published on 29 Nov (1c0df9f2…; the copy here has its private path prefix removed).
Call = "yes" (owner: moved to bons_candidats = at least 3 stroke-built letter-like forms on one line).

| tier | n | owner yes / unsure / no | reader A | reader B |
|---|---|---|---|---|
| Calibration (known text, PHerc. 0343) | 3 | 2 / 0 / 1 | 3 / 0 / 0 | 3 / 0 / 0 |
| P — charts on the awarded surface (one sheet group) | 8 | 4 / 2 / 2 | 1 / 4 / 3 | 5 / 3 / 0 |
| U — charts on other sheets (content unknown) | 9 | 0 / 4 / 5 | 0 / 1 / 8 | 0 / 1 / 8 |
| X — cross-cut squares (not a sheet; negative by construction) | 3 | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 / 3 |

- **No reader said "yes" on any U or X image** (0 of 12 each). Every "yes" is on the awarded surface or on calibration.
- Every AI "yes" is in the expected depth order (desc for charts, asc for calibration); none in both.
- The calibration crop the owner left (lot03_020) shows two forms, half of it has no data: under the three-form rule
  "no" is a correct call. Both AI readers said "yes, 2 forms".
- With the owner's three-form rule applied to the AI readers: A 1 of 8 on P, B 4 of 8.
- The three P charts that come from the two lines chosen without looking at the award: owner yes / unsure / no;
  A unsure ×3; B yes ×3 (one with a single form).

Limits, stated before the run and unchanged: one manuscript; the 8 P charts are one sheet and partly neighbouring
crossings, not 8 independent tests; "on the awarded surface" is a provenance, not a per-letter label; X is a geometry
control, not blank papyrus (its maps are almost empty, so it is an easy negative); no verified blank papyrus exists;
U is unknown, so 0 of 9 is not a false-alarm rate. Key holder, producer and operator were the same agent.
n is small: these are counts, not rates.

Reading: at 1 cm², a chart on a written surface is recognised about half the time by a non-specialist human and by one
of two AI readers, and nothing else in this lot was called. Together with the producer numbers (about 3 % of the
crossings of a line through the right height are on the awarded surface), one blind line of about 50 charts costs about
4 compute units and 50 image reads and yields about one call when text is there. That is a first calibrated price
of a look on a scroll with separated sheets; it is one scroll and it says nothing about compressed scrolls.

Files: `images/` (the 23 images as read), `image_key_opened.json`, `tier_key_opened.json`, `answers_A.md`,
`answers_B.md`, `owner_record.md`, `unblinded_lot03.json`.
