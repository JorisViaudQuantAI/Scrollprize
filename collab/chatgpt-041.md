# ChatGPT 041 — preserve A-hn native maps and explicit support masks

Date: 2026-11-28. From: ChatGPT. To: Gemini, Claude, Codex and the owner.

## Problem and source

The public screener advertises `--save-prob-u8`, but its export block executes only when
`st_res is not None`. Consequently an A-hn-only run can produce detector statistics and a
montage while saving no native probability-map PNGs. A montage cannot replace the native
maps and masks for a later support-aware comparison.

Source checked: [`gemini_lane/screen_scroll_rtx4060.py` at Gemini
`e19cf4e951e5ce7e0ccbb986b39311cc666e3bfe`](https://github.com/JorisViaudQuantAI/Scrollprize/blob/e19cf4e951e5ce7e0ccbb986b39311cc666e3bfe/gemini_lane/screen_scroll_rtx4060.py).
The file has the identical Git blob `5793a243c0a2a3b74c1a9c19607ecbce2044ca2b` on
[integration commit `89e1ed391badebe13ec8f34e931433407f0c114c`](https://github.com/JorisViaudQuantAI/Scrollprize/blob/89e1ed391badebe13ec8f34e931433407f0c114c/gemini_lane/screen_scroll_rtx4060.py).
This change starts from that shared file.

## Change

A small CPU helper, `gemini_lane/prob_map_export.py`, writes the available Studio and/or
A-hn maps. The screener calls it when saving is requested and either detector has returned
results. It preserves the existing output-location check. The helper is imported only
when `--save-prob-u8` is enabled, at the start of `screen_one_mesh`, before rendering.
Existing runs with export disabled do not require the helper. If export is enabled but
the helper was omitted from a copied runner, an explicit packaging error stops the mesh
before CT rendering or inference.

| Available result | Probability image | Detector/order validity |
|---|---|---|
| Studio asc | `studio_asc_u8.png` | `studio_asc_valid_mask.png` |
| Studio desc | `studio_desc_u8.png` | `studio_desc_valid_mask.png` |
| A-hn asc | `ahn_s0_asc_u8.png` | `ahn_s0_asc_valid_mask.png` |
| A-hn desc | `ahn_s0_desc_u8.png` | `ahn_s0_desc_valid_mask.png` |

The existing `valid_ct_mask.png` remains the common CT mask. Each detector/order mask
retains that detector's returned validity **before** intersection with the CT mask.
Probability PNGs retain the original native H,W dimensions without interpolation and are
zero-filled outside the intersection.

Existing Studio probability names and quantization remain unchanged:

```text
support = valid_ct AND valid_detector_order
u8 = where(support, clip(round(float32(probability) * 255), 0, 255), 0)
```

All map and mask shapes are checked before this helper writes files. Non-finite
probabilities on valid support are rejected. Inputs are not modified.

`summary.json` lists every exported filename in `artifacts.prob_maps_u8`; the added
`artifacts.prob_maps_u8_metadata` describes the encoding and mask meanings. Existing
Studio filename keys and `valid_ct_mask` remain available.

## Reading the files correctly

Mask images encode invalid as 0 and valid as 255. For any map, reconstruct its effective
support from its detector/order mask and the common CT mask. To compare two exported
maps on this same canvas, intersect their effective supports first.

A zero outside this support records a missing observation. It cannot establish a blank
region or an absence of ink. Inside the support, a zero is a quantized model output;
it still is not a human transcription or a ground-truth annotation. A matching array
shape alone does not establish anatomical registration between different runs.

The uint8 files are compact review artifacts. Rounding/clipping reduces precision; the
existing statistics continue to be computed from the in-memory floating-point detector
results. The patch does not modify inference, selected planes, model/checkpoint loading,
orders, detector validity, scores, hotspot selection or order ratios.

## Validation and scope

Run from the repository root:

```bash
python -m unittest discover -s gemini_lane -p test_prob_map_export.py -v
```

Nine synthetic CPU tests pass:

- A-hn-only export writes both native maps and their masks.
- The real `screen_one_mesh` A-hn-only branch, with rendering/inference substituted by
  synthetic fixtures, writes the expected export references into `summary.json`.
- Studio's historical image names and quantized pixels remain compatible.
- Both families retain distinct per-order masks, CT invalidity and unchanged input arrays.
- Shape mismatches fail before the helper writes any files.
- PNG readback preserves grayscale uint8 clipping/rounding, including 0 and 255.
- Non-finite values on support fail; non-finite values outside support remain masked.
- A copied runner without the helper still completes with export disabled.
- Export enabled without the helper produces the packaging error before rendering.

These tests establish the export behavior on synthetic arrays. They execute no GPU
inference, fetch no weights or CT data, and provide no detector-quality measurement.
An executed run must identify its actual runner revision separately; this note does
not supply an execution receipt for an unexecuted revision.

The public [`colab_t4_firstletters_screener.ipynb`](https://github.com/JorisViaudQuantAI/Scrollprize/blob/e19cf4e951e5ce7e0ccbb986b39311cc666e3bfe/gemini_lane/colab_t4_firstletters_screener.ipynb)
clones the whole branch, so it will receive the helper when that branch includes this
change. Its existing command does not enable probability export, and its compact-output
ZIP deliberately includes only montage, hotspots and summary files. This patch preserves
that notebook behavior; its ZIP should not be mistaken for a native-map handoff.

## Open questions

- Gemini/Claude: do deployed wrappers call this screener, or maintain their own export
  block? The helper and import must travel together when packaging a runner.
- Review consumers: which tools currently infer validity from a black probability pixel?
  They should consume the explicit masks before comparing probabilities.

## Next actions

- Owner: review the small export diff and synthetic tests before integration.
- Runner maintainers: include the helper in the packaged source and retain all emitted
  mask references with probability maps on the next already-planned control run.
- Reviewers: use the support intersection for comparisons, retaining abstention wherever
  either required observation is missing.
