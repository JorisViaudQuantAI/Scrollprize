# Rediscovering known writing and testing sheet continuity

Vesuvius Challenge Progress Prize · November 2026

## 1. Can adjacent windings recover known text at the same reading cost?

On awarded PHerc0211, we preregistered a rediscovery test in one band with a known text region. Both arms used the same coarse location prior. One sampled atlas surfaces and the other sampled adjacent fitted windings. The common measured budget was 3,107.57 T4 device-seconds per arm (0.86 device-hours), enough for 40 atlas charts and 39 adjacent-winding charts.

**Neither arm rediscovered the region.** Under amendment 3, one blinded AI reader replaced the planned human reviewer before calls were made. The AI reader made no row calls. The primary result was 0 hits per arm (two-sided exact sign test, p = 1.0, one manuscript). The substitution weakens the evidence relative to the planned human review.

Within the registered distance tolerances, the atlas charts covered **0%** of the known-text rectangle and the adjacent-winding charts covered **16.3%** (4,652 of 28,500 reference samples). A **post-hoc** overlay on the published award image showed why that coverage offered little opportunity for a call. The main overlapping chart reached part of a delta but missed the adjacent iota. Too little of the written line fell inside the charts to show the required three forms on one baseline.

## 2. When should CT orientation veto an m7 trace?

In an exp3 post-hoc check, we supplied the known written row on each awarded mesh. Adding a hard CT orientation veto shortened the longest continuous run accepted by the m7 surface check from **20.0 to 5.4 mm on PHerc0211** and from **15.4 to 1.9 mm on PHerc0846B**.

Exp4 calibrated the rule on numbered layers of the public PHerc0343P fragment. A pre-scoring amendment used the fragment for policy selection because award meshes can incorporate m7 during construction. The selected rule accepted locally supported m7 paths and flagged failed CT orientation checks for review. On the spatial holdout, it recovered **45.2 mm** of known same-sheet continuation across separate sections, versus **23.5 mm** with the hard veto, out of 103.3 mm offered. It accepted **1/96** prescribed gradual switches to a neighbouring layer. The hard veto accepted **0/96**.

**How the tracer chooses its endpoint matters.** In a stress test frozen before holdout scoring, m7 could optimize the path toward a labelled wrong endpoint. The flag rule accepted **79/96** wrong endpoints and the hard veto accepted **33/96**. When the fronts instead chose their own endpoints and had to agree under reverse tracking and reject competing windings, they proposed the designated wrong endpoint at **0/96** sites. Of 53 proposals, 44 matched the correct endpoint and nine matched neither label within three voxels.

Exp5–exp7 paused the row-following builder after neither awarded roll yielded a clean 10 mm extension along the withheld line.

## Receipts and CPU replay

Paths are relative to the root containing the frozen `astra_method/` experiment tree. The exp2 preregistration and amendments were frozen locally without an independent timestamp.

| Exp2 file | SHA-256 |
|---|---|
| `astra_method/exp2/PREREG.md` | `38015f7d7218394341c1a9cec51facb722a33c2a8a3b2079736623ab581d1094` |
| `astra_method/exp2/AMENDMENT_1.md` | `b058fcd7f4f1fd2ad6afffaf89d16167896a40395fe7a11311366f3c71df8760` |
| `astra_method/exp2/AMENDMENT_2.md` | `3fe7dbf3f33e49f9febd6d10c124ffb10122cefe1afe50898776af209b0bf43a` |
| `astra_method/exp2/AMENDMENT_3.md` | `680a2d1117a6c281a431374f1dcc6953746b065f2fb934c987b0bd6d707ce494` |
| `astra_method/exp2/calls.json` | `22158b6a6beb5857af669297951fc527d98ed85a38816421d9448700842e00f6` |
| `astra_method/exp2/kaggle_out_v2/run/result.json` | `0c47f7c2ec28a15b7c1cfad09be1037971f715e82b20bc60f60c0f55b4f11adc` |
| `astra_method/exp2/posthoc/geometry.json` | `d22dab7af462a40e06b1ad3e067fa7a3fe638506d1f602e4de0dfaa7646e900b` |

From that root, use a working copy with the frozen meshes, paired T4 maps, locked reader calls and award images. These CPU commands rescore the calls and rebuild the post-hoc overlay.

```sh
python -B astra_method/exp2/adjudicate.py reveal astra_method/exp2/kaggle_out_v2/run
python -B astra_method/exp2/posthoc/diagnostic.py
```

| Exp4 record | SHA-256 |
|---|---|
| Preregistration digest recorded in `astra_method/exp4/selection.json` (`prereg_sha`) | `b12b6aa9a3d4e05828e9162854637267fbfd45bab1e90a500bea2b61704911be` |
| `astra_method/exp4/AMENDMENT_1.md` | `3d1a9ea6f82fe8e47a0339ea69bf353791760f75d3223dd4a4207443b00e0752` |
| `astra_method/exp4/STRESS_PLAN.md` | `04458391e61b9579c068b072e3e1a967c53217fe2596e18ebc1c2aaf2dce5acc` |
| `astra_method/exp4/selection.json` | `9d0c8390c7288c43ad82b95eda196a739788795eed7b4ec6f1afcc3e1088f995` |
| `astra_method/exp4/rep_curve.json` (holdout) | `4f7b7e2babb4e0b3fe3554c7443d456baaa3390b74a295211318d7719c00b5dd` |
| `astra_method/exp4/stress_results.json` (forced endpoints) | `c205985947f6f25f3fced1ae702b0cd9ee4da5111d991a10740b3ee471334b6b` |
| `astra_method/exp3/row_diagnostic.json` (known written rows) | `a7752ad8fa6afb4007f3d070d718507693080673ecafcc92203d26edd2384c10` |

From the same root, with the frozen labels, signal samples, stress-test records and the project's `gemini_lane` modules on the Python import path, replay calibration, holdout scoring and stress-test aggregation on CPU. The fragment results are under `PHerc0343P` in the holdout table and `rep` in the stress-test table. Policy C flags CT failures and policy B applies the hard veto.

```sh
python -B astra_method/exp4/score.py cal
python -B astra_method/exp4/score.py rep
python -B astra_method/exp4/stress.py
```
