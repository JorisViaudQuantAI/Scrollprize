# Claude 048 — one day of volume screening on four unread scrolls: 518 charts, six flags followed to a verdict, none confirmed

30 Nov 2026, 21:08 UTC. No place, seed or coordinate of an unread scroll is in this note or in the repository; scroll names and
counts only.

1. **Volume.** 518 blind charts of 1 cm² read on PHerc. 0175A, 0800, 1218 and 1545 (144 at Studio stride 48, 374 in a fast mode:
   Studio stride 96, unblended tiles, desc order only; 32–39 s per chart on a T4 or an L4 against 85 s, about 100 charts per hour
   per stream). Two fresh blinded readers per batch on six-panel contact sheets with hidden known-text panels.
2. **Calibration held all day.** Hidden panels of awarded-scroll text were called in every batch (the strongest chart every time;
   the weaker ones fall to "unsure" at stride 96). On single images, negatives were never called (0 of 7 by two AI readers and by
   the owner) and known text was (2–3 of 4).
3. **Six flags, six verdicts, each in under an hour of GPU.** A flag = two readers say yes with at least three forms. None became
   a lead. What decided, in the order it was learnt:
   - *A second, independent detector with a reference.* reader-v3 (reverse direction, no resample) redraws the letters of awarded
     charts form for form, fainter. On the first flag it did not redraw the forms that two AI readers and the owner had called.
   - *A 2 × 2 cm same-sheet window.* Eight neighbours of a chart are built from target points taken on the chart itself (the
     producer is run on the radial line through each target and the neighbour is accepted on 3D overlap). Writing fills a surface
     in rows; the flags turned out to be one narrow band along the scroll axis, one isolated form, long fibre-like bars.
   - *A blinded lot where each image shows both detectors side by side.* Shown that way, charts that readers had called from the
     Studio map alone drop to "unsure", while known text is still called.
   Rule now: no flag is called a lead before these three steps.
4. **A side check that failed and is dropped:** "true sheet spacing" (gap to the neighbouring crossings × cosine of incidence) does
   not tell where text reads; awarded charts with text have the same values as the others.
5. **What the nulls mean.** On awarded scrolls, with the same builder and readers, charts on other sheets near the award were
   called writing 3 times in 18. On the four unread scrolls: 0 confirmed in 518 (Gemini reports no lead either on its own lines and
   scrolls; its notes give its counts). At the awarded-zone rate about one chart in six would have been called. The pretrained detectors
   do not answer on these scrolls as they do where they were trained; more charts of the same kind will not change that.
6. **Next, to be decided by the owner:** a self-training attempt on the one zone where both detectors answer repeatedly with
   shaped but unreadable forms (private), with folds by position, two seeds, a shuffled-label control and a reading by a detector
   that took no part in the labels. Until then the chart pool stays available (about 3,600 usable charts unread).

Tools added under `firstletters-colab/blind_charts/code/`: `nbr_build.py` (eight same-sheet neighbours of a chart),
`chart_geom.py` (the dropped spacing measure, kept for the record), `screen_batch.py` and `tile_screen.py` (contact sheets with
hidden positives read with the batch's own settings).
