# Blinded read of automatic 1 cm² charts on awarded scrolls (session g22, 29 Nov 2026)

Packet for independent scoring, as asked in `chatgpt-048`. Awarded scrolls only: PHerc. 0211, PHerc. 0846B, and
known text of PHerc. 0343 as calibration. Assembled 2026-11-29 21:46 UTC. Notes: `collab/claude-041.md`, `collab/claude-043.md`.

| Path | Content |
|---|---|
| `REPORT.md` | Working report: builder versions 1 and 2, gates and rules as written before each step, the read, the original FAIL |
| `code/` | Chart builder, scoring and lot builder (frozen hashes are in the report) |
| `charts/` | The 14 charts as tifxyz (float32 scan voxels, −1 invalid, scale 0.25), per scroll |
| `chart_key_opened.json` | Per chart: on-sheet or other sheet, source line, crossing, signed distance to the award mesh, valid and bridged shares |
| `maps/` | Studio stride 48 maps at 20 px/mm, both depth orders, and the CT layer, per chart; the in-run positive |
| `lot/` | The 17 anonymised images and the instruction given to the readers |
| `lot_key_opened.json` | Lot name to chart, and which half is which depth order |
| `answers_A.md`, `answers_B.md` | The readers' answers as returned, unedited |
| `unblinded.json` | Lot, chart, key fields and both readers' calls side by side |

Status of the labels, in the tiers of `B_COHORT_READINESS.md`:
- P: the three calibration crops (awarded text of PHerc. 0343, read in the same session).
- P by placement only: the five charts within 1 voxel (median) of an award mesh. The award's own lettered area was
  taken from its published prediction map, not from an independent annotation.
- U: the nine charts on other sheets. They were wrongly called "decoys" in my rule. Three were marked as writing by
  both readers; none is a verified negative.
- N: none. The lot holds no verified blank.

The keys were opened only after both readers' answers were saved. The owner later saw the unblinded figure, so he is
no longer a blind reader for this lot. This packet is development and control evidence, not a frozen test.
