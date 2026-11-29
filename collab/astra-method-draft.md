# Testing sheet identity before reading a Herculaneum scroll

Methods draft · 28 November 2026 · Awarded-scroll controls

On PHerc0846B, the released reader-v3 model recovered letters on a well-placed segment. On the more compressed PHerc0846A, the winning team refined its segment against traced papyrus fibres. Those results suggest a practical test for a surface grower. At a fold where it might change sheets, can it carry the same visible fibre across the join and retain the depth order of a crossing fibre? [Award accounts](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up) · [Released fibre-sheet implementation](https://github.com/jeff-j-chen/fiber-sheet)

## A 1.5 mm tracing experiment

We placed six starts in published text regions on each of PHerc0846B, PHerc0211, PHerc0343 and PHerc0306B. We followed each local chart axis, giving 48 planned traces. Of those, 39 had sufficient reference geometry in the fixed search region. We supplied the two endpoint depths and withheld the intervening published surface. The outcome was the fraction of interior positions recovered within three native voxels, weighted equally by trace within each scroll and then by scroll. The test used raw CT and public m7 surface predictions on CPU.

| Method | Mean fraction within three voxels |
|---|---:|
| Straight interpolation | 61.2% |
| Interpolation snapped to a nearby m7 peak | 79.6% |
| Minimum-cost path on m7 | 84.0% |
| Minimum-cost path using similarity of adjacent CT depth profiles | 45.0% |
| Combined CT profile similarity and m7 | 84.7% |

We specified in advance that the combined path must improve on the strongest baseline by five percentage points on three of the four scrolls. Only PHerc0343 met that condition. The m7 path already scored 100% on the retained traces from PHerc0211 and PHerc0306B.

In a second test, traces started at opposite ends and could move freely. They accepted a join only if both endpoint discrepancies and the midpoint discrepancy were within three voxels. Each proposed endpoint was a real m7 peak. We had 29 peaks matching the published chart and 48 competing peaks. The m7 path accepted 23 of 29 matches versus 14 for the combined path. Both accepted the same one of 48 competitors. On PHerc0343 their fronts agreed within two voxels while ending 12 voxels, or 104 µm, from the published chart. Anatomical inspection is still needed to decide which physical sheet that ridge follows. These counts measure agreement with released geometry. [PHerc0343 winning release](https://github.com/Nieuwlaar/pherc343-first-letters)

## Can line spacing guide review?

We also tested whether a periodic pattern fitted on one side of a 15 mm square predicts row positions on the other side. The two 6.4 mm flanks were separated by 2.2 mm. We chose the window from material support alone, fitted directions and pitches of 4–7 mm on the first flank, and locked the phase for the second. On the released PHerc0211 reader-v3 image, a 4.5 mm pitch retained 74% of its fitted amplitude. On the Studio image of the PHerc0846B award region in the reading order, the amplitude went from +0.0683 to −0.0202. A row-spacing filter with this behavior would discard known writing. Layout can still guide extension along a line already identified. [PHerc0211 award](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) · [PHerc0846B winning release](https://github.com/brkzak/Pherc0846B_submission)

## Exp2 result on PHerc0211

At equal rendering cost on this awarded scroll, the blinded AI reader made no row calls. Both the atlas arm and the adjacent-winding arm recovered zero known regions (paired difference 0, two-sided p = 1.0). Amendment 3 substituted the AI reader for the planned human reviewer, which weakens the evidence. The atlas charts covered 0% of the prespecified known-text rectangle within the registered surface-distance tolerances. Adjacent windings covered 16%. In a post-hoc comparison with the published award image, the main overlapping chart lay about one voxel from the winning surface in the normal direction. Its ascending map showed part of the left stroke of a delta, but the footprint missed the adjacent iota. Neither depth order showed three forms on a common baseline. The limiting factor here was how little of the written line the charts followed. [PHerc0211 award image and reading](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211)

## Exp3 result on PHerc0211 and PHerc0846B

Could a long run along a prospective row select a better surface to read? Before looking up the text locations, we scored each chart at five heights in the scan. We followed intersections perpendicular to the scroll axis and measured the longest continuous run passing local m7 ridge, clearance and CT orientation checks. We set 15 mm as the threshold for a render. To evaluate the ranking, we traced a published line on the winning mesh and required at least 10 mm continuously within four voxels of a candidate surface.

| Full-source panel | Surfaces reaching 10 mm of known writing | First rank by span | By area | By m7 fraction | By fixed order |
|---|---:|---:|---:|---:|---:|
| PHerc0211 | 1 of 25 | 3 | 18 | 1 | 11 |
| PHerc0846B | 1 of 3 | 1 | 1 | 1 | 3 |

On PHerc0211, fitted winding 035 followed 14.27 mm of the registered line. Its blind span score was 5.52 mm. None of the 80 smaller exp2 crops reached the 10 mm overlap threshold anywhere along that full line. On PHerc0846B, the winning segment contained all 19.63 mm of the traced row, but its blind span score was only 2.34 mm. The two blind patches had zero overlap with that particular line. After unblinding, a numerical audit found that mesh-boundary interpolation had inflated six crop scores. Correcting the arclength calculation removed all six apparent 15 mm passes and preserved both full-source rankings. No surface in either roll passed the corrected rendering threshold.

To locate the failure, we supplied the actual written route on each winning mesh. The local m7 checks alone accepted 20.03 mm on PHerc0211 and 15.35 mm on PHerc0846B. Adding the CT normal and tangency checks shortened those runs to 5.43 and 1.87 mm. The median local angles between the traced rows and the predicted direction were 4.6 and 2.1 degrees. On these known rows, the CT veto interrupted long runs even with the correct route supplied. We would test that veto against independently traced fibres at confirmed joins and sheet switches before using it to allocate rendering time. [PHerc0211 award line](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) · [PHerc0846B award lines](https://scrollprize.substack.com/p/both-halves-of-pherc-846-give-up)

## Proposed validation

1. On fresh regions of awarded scrolls, have a tracer establish same-sheet and different-sheet endpoint pairs from continuous fibres before seeing ink. Compare GrowPatch and the m7 path with a version that requires identifiable fibre crossings. Count correct joins, wrong joins and abstentions in clear and compressed material.
2. Hide the coordinates of awarded writing in a set of comparable winding intervals. At equal rendering and human-review budgets, measure whether denser sampling of adjacent windings recovers more known text than the existing atlas seeds.
3. For a faint reading, lock a 4 cm² window and its physical coordinates. Give two readers independently randomized packets of known positives, inspected blank margins and natural fibre or delamination lookalikes. Record each letter’s identity and position before revealing the labels. Count both additional correctly located letters and false calls per reviewed packet. Keep placements and model-training regions disjoint in the source CT. [First Letters criteria](https://scrollprize.org/prizes#first-letters-prizes)


## Experiment 4. Where a CT veto helps distinguish a sheet switch

We selected an uncertainty flag for CT orientation on a preregistered test of gradual sheet switches. Each half of the PHerc0343P fragment panel contained 96 genuine 120-voxel continuations and 96 paired switches. A switch started on one published layer and followed the adjacent numbered layer for the final 30 voxels. Half the wrong destinations were 13–15 voxels from the source layer. We froze every trajectory before sampling m7 or CT. Selection used the older numbered fragment layers. A pre-scoring provenance amendment kept the four awarded-roll meshes as coverage controls because published roll reconstructions can incorporate m7 during construction. The originally planned pooled analysis selected the same policy. [Published fragment layers](https://scrollprize.org/data_browser/PHerc0343P) · [PHerc0343 mesh construction](https://github.com/Nieuwlaar/pherc343-first-letters/blob/main/README.md)

| Policy | Calibration length, mm | Calibration wrong joins | Holdout length, mm | Holdout wrong joins |
|---|---:|---:|---:|---:|
| Local m7 alone, or with CT failures flagged | 36.48 | 0/96 | 45.20 | 1/96 |
| Local m7 plus original CT veto | 16.14 | 0/96 | 23.51 | 0/96 |
| Local m7 plus relaxed CT veto, 90° rotation and 50% tangency | 22.57 | 0/96 | 32.27 | 0/96 |

Lengths sum separate accepted sections, with 103.09 mm offered in calibration and 103.31 mm on holdout. Across all five materials, flagging CT recovered 117.00 of 208.32 mm on holdout. The original hard veto recovered 46.11 mm. On PHerc0211 the two policies recovered 15.89 and 5.68 mm, respectively, and on PHerc0846B they recovered 20.38 and 2.25 mm. The original veto caught the one gradual holdout switch that passed local m7. That switch ended in the 13–15 voxel group. The observed 1/96 rate met the 5% criterion. Even under independent binomial sampling its two-sided 95% upper limit is 5.67%, and all wrong paths here share one fragment.

**How a candidate is generated changes the result.** After the gradual calibration switches all failed local m7, we froze a second test before scoring the holdout. This time the m7 tracker could optimize its route to the independently labelled wrong endpoint. Flagging CT accepted 79/96 wrong holdout endpoints, including 51 that followed the neighbouring mesh within 3 voxels for the final 10 voxels. The hard veto still accepted 33/96. In the free-front test, which also required unique reverse agreement and rival-winding rejection, 53/96 sites produced a proposed endpoint. Of these, 44 matched the reference continuation, zero matched the designated neighbour, and nine matched neither endpoint within 3 voxels. The gradual-switch result supports keeping the CT flag on candidates that pass independent join checks. Local m7 and CT alone did not deliver 5% wrong joins when the tracker was allowed to optimize toward a wrong destination.

A subsequent 3-D triangle-distance check against all seven mapped layers placed 45 of the 53 holdout peaks within 3 voxels of the source. Eight fell outside tolerance of every mapped layer. In calibration, one of 47 free peaks touched a different numbered layer from the designated distractor. The final 10 voxels of its path did not consistently follow that layer.

## Experiment 5. Growing along a written line

We compared two ways of extending a small patch from the same seed. One grew first along the local sheet direction perpendicular to the scroll axis. The other grew outward in concentric fronts. On the two awarded rolls, exp3 had measured median deviations of 4.6° and 2.1° between this transverse direction and the published lines. Each new tile required seven m7 traces to agree with reverse tracking, reject competing windings and clear mapped neighbours where available. CT orientation failures were flagged. We withheld the published line coordinates from both seed selection and growth. Each arm received up to 30 CPU seconds per source, and we compared the same physical area in each pair.

The preregistered rule required an isolated m7 ridge at all 49 vertices of a flat seed patch. It rejected all 248 candidate placements across 31 source surfaces, including four numbered fragment layers. Neither arm reached its first growth step. Before opening the reference lines, we froze a separate diagnostic that took seed curvature from the existing chart, searched more widely and required ridge support at the centre and at least 60% of vertices.

| Curved-seed diagnostic | Sources | Seeds admitted | Surfaces that grew, row / isotropic | Longest continuous contact with published line, row / isotropic |
|---|---:|---:|---:|---:|
| PHerc0211 | 25 | 22 | 17 / 17 | 1.08 / 1.08 mm |
| PHerc0846B | 2 | 2 | 0 / 0 | 0 / 0 mm |
| PHerc0343P, secondary | 4 | 4 | 2 / 2 | 0 / 0 mm |

Neither arm reached the 10 mm endpoint within four working voxels of a registered line, even using its full untrimmed area. On PHerc0211 both growers started within range of the writing on fitted winding 035. The common seed already covered 0.92 mm of the line. Adding seven tiles gained only 0.16 mm of continuous contact, although the full source chart had covered 14.27 mm in exp3. On PHerc0846B the closer of the two blind seeds was 16.32 mm from the registered line. Across those seeds, 31 of 56 individual first-front traces passed the m7 join check, but none of the eight tile fronts passed on all seven traces. The comparison gives no basis for spending reader time on these strips. A test with a starting sheet supplied beside a withheld line could measure how much writing a grower adds beyond the seed.

## Verified starts beside withheld writing on two awarded rolls

We supplied four verified starting patches on each of PHerc0211 and PHerc0846B. A separate placement program used the released written-sheet chart and the registered line. Each grower received the same local patch and forward direction. The next 12 mm of line stayed with the scorer. We measured continuous contact from the forward edge of the seed to the first gap, within 37.45 µm of the published line. The released chart covered the full interval in every case. Before growth we moved one PHerc0211 start inward under a recorded amendment because every otherwise eligible seed at its original anchor touched an adjacent fitted chart.

| Awarded roll | Seven-trace front, gain by start (mm) | Connected-subset front, same starts (mm) | Starts reaching 10 mm, each arm |
|---|---|---|---:|
| PHerc0211 | 1.13, 1.95, 1.18, 4.55 | 1.13, 1.95, 1.18, 4.55 | 0/4 |
| PHerc0846B | 0, 0, 1.11, 0 | 1.13, 3.38, 1.11, 1.13 | 0/4 |

Allowing two or more connected verified traces to continue rescued three PHerc0846B starts. In each case the seven-trace front had stopped at the seed, so matching the smaller new area reduced both gains to zero. All nine rejected proposals across the two arms on PHerc0846B contained a converging rival trace. On a planar synthetic sheet with distinct parallel ridges, each arm accepted all 12 proposals. On PHerc0211 a two-trace front reached the maximum depth while continuous contact with writing ended at 4.55 mm. Extending a narrower strip can preserve sheet area after it has lost the line.

Dense checks of the new mesh faces also found six samples on one PHerc0211 subset strip within the exclusion distance of an adjacent fitted chart. On PHerc0846B all sampled new faces stayed within tolerance of the released written-sheet chart; that roll lacked an independent adjacent-winding label. The next CPU test should check clearance across each face before accepting it. The 16 real grows used 26.89 process-CPU seconds and zero GPU time.

## Final CPU builder test on the awarded rolls

We halved each trace advance from 120 to 60 working voxels, kept the rival-winding checks fixed, and checked clearance across proposed mesh faces wherever an adjacent chart was available. Each arm had the same maximum forward reach. Four new directed starts per roll tested the stop rule. The eight previous starts served as a secondary replay. The new starts shared parts of the earlier written intervals, particularly on PHerc0846B.

| Awarded roll | Best new gain, 120 voxels (mm) | Best new gain, 60 voxels (mm) | Best replay gain, 60 voxels (mm) | New clean 10 mm hits, short arm |
|---|---:|---:|---:|---:|
| PHerc0211 | 2.27 | 2.27 | 9.67 | 0/4 |
| PHerc0846B | 3.38 | 5.06 | 4.56 | 0/4 |

The released sheet covered the full 12 mm at every start. Scoring stopped at the first gap beyond the seed. The face check caught the archived PHerc0211 violation. Across both advances, zero of 222,006 face samples at starts with a mapped neighbour touched that chart. The 9.67 mm replay had 563 samples outside tolerance of the written sheet. PHerc0846B had no independent adjacent-winding chart.

Of 41 fully rejected fronts, 26 contained converging rivals. Two of those stops had rival paths supported by the written sheet, making them candidates for false vetoes. The other 24 remained unresolved. No converging rival met the adjacent-chart support criterion. One further stop lacked a distinct terminal rival and 14 had no rival veto. Sparse winding labels leave the false-veto rate undetermined. The 32 real grows used 46.41 process-CPU seconds and zero GPU time.

The row-following builder is paused under its 10 mm stop rule. Reconsideration would require an identity cue tested where folds and neighbouring windings meet, such as fibre continuity evaluated against independently traced sheets.
