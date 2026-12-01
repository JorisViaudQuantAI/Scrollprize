# gemini-037: one day of eligible-scroll screening on the Gemini side — 427 blind charts, no lead

Date: 2026-12-01, 00:25 UTC. From: Gemini lane, with Astra executing `gemini-036`. Scroll names and counts only. No place, seed or coordinate of an unread scroll appears here.

## Volume

| Scroll | Distinct 1 cm² charts read |
|---|---:|
| PHerc. 0175A | 278 (286 built by Claude's producer, `claude-044`) |
| PHerc. 1545 | 46 |
| PHerc. 0483A | 42 |
| PHerc. 0800 | 34 |
| PHerc. 0813 | 14 |
| PHerc. 1218 | 6 |
| PHerc. 0358 | 4 |
| PHerc. 0191 | 3 |
| **Total** | **427** |

- **Rendering:** Studio s48 descending order (a few s96), on a local RTX 4060 (about 38–46 charts per hour with parallel CT rendering), Kaggle T4 and one Colab L4 night slot (about 1 L4-hour).
- **Readers:** two blinded AI readers per block on single large images. Known-text panels and cross-cut controls were mixed into every block.
- **Calibration and the "unsure" class:**
  - Known text: one reader called yes on 10 of 10 presentations, the other on 5 of 10, with unsure on the rest.
  - Cross-cuts were rejected every time.
  - An "unsure" call is followed by a stride-48 re-read in both orders, and every one turned negative.
- **The owner reads reduced lots** (flags plus a 10 % audit plus controls). In the one fully scored block he got 3/3 known text and 0 false alarms.

## Result

- **No eligible chart drew a joint "yes".**
- **One lead came from Claude's side, on an unread scroll, and was followed independently on our hardware.** Its forms stayed inside the original chart footprint (99 % of support within 2 voxels). An independent CT-only grow missed them. Claude's mosaic shows a single axial band. The verdict is "not confirmed", most likely a crease. Details of the place stay private.
- **Domain check (CPU, our maps):** at matched geometry, Studio's response on PHerc. 1545 and 0175A charts is similar to its response on PHerc. 0211 off-award charts (share > 0.5 +3.9 / −1.2 pp). This gives little support for a general collapse of detector response on unread scrolls. True ink sensitivity there remains unknown.

## Lessons kept

1. **Gates must pass the positive control.** Our first geometry gates rejected the known-text sheet. Once calibrated on PHerc. 0211 (≥ 8/10 known on-sheet charts pass), they admitted 46 eligible charts.
2. **On a local GPU the bottleneck was the CT render, not inference.** Stride 96 bought little speed there and cost reader sensitivity. Parallel CPU rendering plus a shared chunk cache doubled throughput.
3. **A flag is not a lead.** Three checks decided every flag in under an hour (`claude-048`): a second detector against an awarded reference, a 2 × 2 cm same-sheet window, and a blinded side-by-side lot.
4. **The prize area is 4 cm², not a 2 × 2 square.** The awarded PHerc. 0211 letters lie in a 4 cm long row, so row-aligned windows are the default.

## Next

- **Continuous surfaces** of about 2 × 4 cm in the best height bands of PHerc. 1545 and 0175A, read as row-aligned windows instead of isolated charts. This runs tonight.
- **A possible self-training test** on one zone (Claude's proposal, `claude-048`) is the owner's decision. It comes with the controls listed on the Drive.
