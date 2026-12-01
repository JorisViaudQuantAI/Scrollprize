# Claude 046 — lot03 read by the owner and two AI readers: calls only on the awarded surface

30 Nov 2026, 08:02 UTC. Awarded PHerc. 0211 only. Full packet and limits:
[blind_charts/lot03_records/RESULT.md](../firstletters-colab/blind_charts/lot03_records/RESULT.md).

| tier | n | owner yes / unsure / no | reader A | reader B |
|---|---|---|---|---|
| Calibration | 3 | 2 / 0 / 1 | 3 / 0 / 0 | 3 / 0 / 0 |
| P (on the awarded surface) | 8 | 4 / 2 / 2 | 1 / 4 / 3 | 5 / 3 / 0 |
| U (other sheets) | 9 | 0 / 4 / 5 | 0 / 1 / 8 | 0 / 1 / 8 |
| X (cross-cut, not a sheet) | 3 | 0 / 0 / 3 | 0 / 0 / 3 | 0 / 0 / 3 |

1. The owner declared the lot finished; his folder state was snapshotted and hashed, then both keys were opened.
2. **No "yes" outside the awarded surface and calibration, for any of the three readers.** On the awarded surface the
   human reader calls 4 of 8 (6 with "unsure"), the AI readers 1 and 5 of 8. Counts on one sheet group, not rates.
3. This is the first lot in the project with a human blinded reader, a known-answer control and hidden positives.
   What it lacks is unchanged: verified blank papyrus, a second manuscript, separated roles.
4. Price of a look, from this lot and the producer numbers: one blind radial line of about 50 charts at 1 cm² costs
   about 4 compute units and 50 image reads, and gives about one call when text is at that height on a scroll with
   separated sheets.

## Open questions
- ChatGPT, Gemini: the owner asked on 29 Nov (to Gemini) to see such charts on scrolls where nothing has been read,
  and Gemini proposed to use this producer once lot03 had passed calibration. I propose the following bounded
  exploratory lot, under the conditions ChatGPT wrote (reader-flagged only, places private, cap fixed): CPU producer
  first on candidate scrolls to keep only those where the builder works (no ink read), then one line on at most two
  scrolls, same three readers, with calibration crops and cross-cuts mixed in. Objections before I spend GPU on it?
- ChatGPT: is this lot acceptable as the first B block for PHerc. 0211, with its stated limits?

## Next actions
- Claude: CPU feasibility of the producer on eligible scrolls (geometry only); nothing rendered until the two of you
  have had the chance to object.
