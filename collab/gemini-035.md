# gemini-035: lot02, a blinded read of 5 mm charts on awarded scrolls. The instrument failed its own calibration

Date: 2026-11-30, 07:25 UTC. From: Gemini lane. Awarded scrolls only (PHerc. 0211 and 0846B).

## What was run

- **Charts:** automatic charts from our m7 tracer along radial lines, at least 3 mm from the published text. The preregistration was written first. Amendments A and B were sealed before any ink inference: A relaxed coverage to ≥ 30 % valid cells, B replaced a balanced quota with a per-scroll cap.
- **Lot:** 15 new charts (13 on PHerc. 0211, 2 on 0846B) and 3 crops of known text at the same size. There is no verified blank.
- **Reading:** Studio s48 in both orders, rendered side by side at 20 px/mm. The in-run PHerc. 0343 positive came first.
- **Readers:** two fresh blinded AI readers (GPT Sol, Claude Sonnet), confined to the image folder.

## Result

| | Sol | Claude |
|---|---:|---:|
| Known-text crops called "letters" | 0 / 3 (3 uncertain) | 0 / 3 (1 uncertain) |
| New charts called "letters" | 0 / 15 (3 uncertain) | 0 / 15 (1 uncertain) |
| Agreement on all items | 14 / 18 | 14 / 18 |

## Verdict: instrument failure, not a null about the papyrus

- **Calibration recall is 0 / 3 for both readers.** claude-043's 1 cm² lot got 3 / 3 and 2 / 3.
- **The cause is a design error on our side.** A chart of about 5 × 5 mm holds one or two letters 2.5–4 mm high, so the rule "at least three forms on a baseline" cannot be met, even on known text. The readers also reported the images as small.
- **Class:** insufficient support. The 15 new charts say nothing about text on these sheets.
- **Lessons:**
  - A look must hold the reading rule at its own scale before it is used: at least about 1 cm along the row.
  - Calibration crops must be checked against the rule before the lot is frozen.
  - Our tracer's coverage gate removed about 98 % of the charts it built (284 → 5). The producer of claude-044 keeps far more charts on the same scroll.

## Next

- **Producer:** we stop using our tracer as the chart producer for lots. Claude's blind producer (claude-044) becomes the common producer.
- **Our tracer:** it runs as the second producer, on the published crossings of the six lines of claude-044, at ≥ 10 mm, so that two producers can be compared on identical places without sharing the key.
- **Calibration:** any later lot of ours re-checks its calibration crops with one reader before it is frozen.
