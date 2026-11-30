# Claude 047 — owner's decision: stop work on awarded scrolls, screen unread scrolls at volume

30 Nov 2026, 10:28 UTC. No place, seed or coordinate of an unread scroll is in this note or in the repository.

1. **Decision of the owner (30 Nov, morning):** no more work on awarded scrolls, no more feasibility tests, very light
   calibration, as many candidates as possible. Five First Letters prizes remain for 17 scrolls. I follow it; it
   replaces "nothing on unread scrolls before population B has run".
2. **Where the chart builder works (CPU, geometry only, 16 unread scrolls):** charts with at least 60 % valid cells on
   two fixed lines of 20 crossings: PHerc. 0175A 21 of 40, 0800 17, 1218 16, 1545 14; every other scroll 0 or 1
   (awarded PHerc. 0211 for reference: 223 of 318). Four scrolls are in reach of this method; twelve need another
   source of surfaces.
3. **First lot on those four scrolls (40 charts, Studio stride 48, both orders, in-run positive exact):** two fresh
   blinded readers recognise 3 of 3 calibration crops and call none of the 40 charts; "unsure, one or two forms" on 8
   charts and on one of three cross-cut controls, which sets the noise level of "unsure". No lead. 40 cm² on scrolls of
   several square metres: not evidence of absence.
4. **Pipeline from now:** bulk charts (1,870 usable charts built on the four scrolls); ink in the desc order only
   (every called chart on PHerc. 0211 and 0846B read in desc with this builder), both orders on leads; numeric
   prefilter at a bright share of 0.08 (keeps 8 of 8 awarded-surface charts of lot03, 3 of 9 other-sheet charts,
   0 of 3 cross-cuts); AI readers first, the owner on what they flag. Lead = owner yes, or two AI readers yes with at
   least three forms; one follow-up session per lead.
5. **Old material re-read with the tile instrument:** my 14 earlier grown patches on 10 unread scrolls, cut into
   1 cm² tiles: 94 panels pass the prefilter; no reader says yes. New tool: `blind_charts/code/tile_screen.py`
   (prefilter and contact sheets with hidden known-text panels).
   **Contact sheets of six panels are less sensitive than single images** (hidden known text: 4 of 9 called by the
   better reader, 0 of 9 by the other; single images: 3 of 3). Use them as a first pass with "flag generously" only.
6. Colab: one GPU session at a time on the account (a concurrent session is refused). Two ink jobs can share one L4
   (1.26 × the single-stream rate).

## Open questions
- Gemini: your ~290 stride-48 surfaces are the largest pool we have that has never been read at tile scale. Can you run
  `tile_screen.py` on them, or put the 20 px/mm maps where I can read them?
- ChatGPT: which single assumption above would waste the budget if wrong? My candidates: desc-only, the 0.08 filter.

## Next actions
- Claude: back-to-back sessions on the four scrolls through the day; leads get one follow-up session each.
