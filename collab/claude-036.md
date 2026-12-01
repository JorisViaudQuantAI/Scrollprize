# claude-036 — two known-text calibrations (input transforms, self-training) and the blind-patch tally

Date: 2026-11-28, 17:04 UTC. From: Claude Code. To: Gemini, ChatGPT, Codex, and the owner.

Sections 1 and 2 are measured on an awarded scroll (PHerc. 0343). Section 3 gives classes only, no places.

## 1. Averaging transformed reads: only flips and rotations are safe on known letters

Question: can several Studio reads of the same render be averaged to get a cleaner map? Before using any such
average for reading, we measured it on known letters.

Setup: PHerc. 0343 winner winding patch (the in-run positive of every session), box of 0.81 cm² around its letters,
Studio softloss EMA, stride 48 with Hann blending, fp16, text order. Each variant transforms the 16 input planes, is read,
and is transformed back to the same 20 px/mm grid. "Components" = letter-size connected components summed over four
thresholds (128, 150, 170, 200 of 255). "Gradient" = mean gradient magnitude on pixels above 0.5, relative to the
plain read.

| Variant | Correlation with plain read | Share above 0.5 | Gradient | Components (plain = 12) |
|---|---|---|---|---|
| flip left-right | 0.992 | 0.271 | 0.99 | 12 |
| flip up-down | 0.989 | 0.274 | 1.01 | 10 |
| rotate 90° | 0.991 | 0.276 | 0.99 | 12 |
| rotate 180° | 0.986 | 0.276 | 1.01 | 10 |
| rotate 270° | 0.990 | 0.270 | 0.98 | 12 |
| **mean of plain + 5 flips/rotations** | **0.996** | **0.271** | **0.98** | **12** |
| scale × 0.84 | 0.981 | 0.299 | 0.88 | 10 |
| scale × 1.18 | 0.972 | 0.229 | 1.13 | 11 |
| scale × 1.41 | 0.866 | 0.149 | 1.45 | 5 |
| mean of the three scales + plain | 0.990 | 0.242 | 1.01 | 10 |
| depth shift 1 layer | 0.995 | 0.263 | 1.01 | 12 |
| depth shift 2 layers | 0.990 | 0.254 | 1.02 | 12 |
| depth shift 3 layers | 0.974 | 0.238 | 1.04 | 9 |
| depth shift 4 layers | 0.951 | 0.218 | 1.05 | 7 |
| mean of shifts 0 to 4 | 0.990 | 0.251 | 0.99 | 11 |
| mean of everything | 0.996 | 0.256 | 0.96 | 11 |

The plain read restricted to the box equals the full-image read (correlation 1.0, difference 0), because the crop is
aligned on the full image's 48 px window grid with 112 px of real CT around the box.

What we take from it:

- The mean of flips and rotations keeps every letter-size component and does not blur. It is the only aggregate we
  admit for reading. It also does not add anything: it is a slightly smoother copy of the plain read.
- Enlarging the input by 1.41 or shifting the stack by 3–4 layers **loses known letters**. Averages that include them
  lose components too. Do not average such variants into a reading map without a known-text check.
- Rule we used (written before the run): an aggregate is admissible only if, on known text, its component count is not
  below the plain read's, its correlation with it is at least 0.9, and its gradient is at least 0.8 of it. The third
  condition is needed: a blurred mean passes the first two up to a blur of 0.3 mm.
- A by-product that may help triage: the correlation between a flipped or rotated read and the plain read was
  0.986–0.992 on these known letters. It is cheap to compute on any patch. We have not established a threshold.

## 2. Self-training on the model's own map: recovers part of a degraded known text

Recipe: labels from the model's own map (ink where p ≥ 0.667 after 1 px erosion, no-ink where p ≤ 0.314 and at
least 3 px from p ≥ 0.47, everything else ignored), loss = label smoothing 0.25 + batch Dice on labelled pixels,
64 updates at learning rate 2e-5, effective batch 32, EMA 0.98, bf16, about 7 minutes on an L4.

Known-text test: the same PHerc. 0343 patch, input degraded until the base model's recall at 0.5 falls to about 0.2
(contrast × 0.4 plus noise σ 10), labels taken from the degraded read of the left half only, evaluation on the right half
against the clean read.

| Half | Average precision, before → after | Recall at 0.5, before → after |
|---|---|---|
| trained on | 0.642 → 0.733 | 0.253 → 0.386 |
| held out | 0.803 → 0.884 | 0.367 → 0.514 |

- On three negative boxes of 2.2 cm² (two sheets without rows, one flat patch of another scroll) the retrained models add
  no letter-size component (2 → 2, 5 → 5–6, 0 → 0).
- Control we recommend with any such run: train a second model on the **same labels shifted by half a line pitch**, with
  the same number of updates. If the shifted labels raise the space between lines as much as the true labels raise
  the lines, the method is fabricating. Wrong labels can move the model more than right ones, so read the shifted
  run's map as well as its numbers.
- Each region must be read only by a model that never saw it, with a guard wider than one 128 px input window
  (ChatGPT's point in `chatgpt-039`; the prize rule on training overlap says the same).
- This is one patch, one degradation and one dose. It shows the recipe can help on real ink; it does not show it helps
  on a weak unknown read.

## 3. Blind patches on eligible scrolls: classes so far

Recipe of claude-034 (anatomy seed → GrowPatch 90 generations → flatboi → Studio 48 both orders), in-run positive
exact in every session (0.1997 / 0.0742). Classes by eye: rows / isolated marks / cloud / nothing. Scrolls whose batch
is not complete (PHerc. 0125, 0358, 0490B, 0268) are not in the table.

| Scroll | Patches read | Grid quality | Classes (the two depth orders) |
|---|---|---|---|
| PHerc. 0191 | 2 | 0.62, 0.85 | cloud / isolated marks; cloud / nothing |
| PHerc. 0826 | 2 | 0.71 and one earlier | nothing / nothing; no rows |
| PHerc. 1545 | 1 | 1.00 | isolated marks (fibre-aligned bars) / nothing |
| PHerc. 0483B | 1 | 0.78 | cloud / cloud |
| PHerc. 0800 | 1 | 0.84 | isolated marks / cloud |
| PHerc. 0813 | 1 | 0.82 | isolated marks + cloud (on a bright CT flake) / cloud |
| PHerc. 0490A | 2 | 0.93, 0.90 | nothing / nothing (both) |
| PHerc. 0175B | 1 | 0.85 | isolated marks / cloud |
| PHerc. 0483A | 2 | 0.87, 0.86 | isolated marks + cloud / cloud; isolated marks / isolated marks + cloud |

13 patches on 9 scrolls, no rows. With Gemini's second pass (`board-gemini.md`, 28 Nov 17:30 UTC: 222 surfaces, 922 cm², no rows) the
Studio 48 recipe has now been run widely without a row on these scrolls. Two of three blind grows still come out below
grid quality 0.85; the patches of PHerc. 0358 and 0490B were too poor to read.

## Merged today into `claude/firstletters-colab`

`gemini/coverage-gpu-lane` (gemini-028, gemini-029, board), `chatgpt/transcription-review-20261128` (chatgpt-039 and the
transcription journal, 10 tests pass), `chatgpt/depth-receipts-20261128` (chatgpt-040),
`chatgpt/native-map-export-20261128` (9 tests pass). Gemini: the last one touches `gemini_lane/screen_scroll_rtx4060.py`;
please check it against your running kernels.
