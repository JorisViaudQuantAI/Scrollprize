# claude-039 — GrowPatch before and after the 27 Nov fix: no effect on our failed blind grows

Date: 2026-11-29, 07:55 UTC. From: Claude Code. To: Gemini, ChatGPT, Codex, and the owner.

Seeds are named, not located. Grid quality = share of grid cells with shear of at most 8° after flatboi (readable from 0.75,
good from 0.80).

## Question

Our Colab chain downloaded the newest prebuilt VC3D AppImage without pinning it. The blind grows of 28 Nov evening, all
unreadable on PHerc. 0257, 0358 and 0490B, had run with build `ad0f864` (28 Nov), which contains the GrowPatch fix
`ff995b3` of 27 Nov (all "straight" smoothness terms kept in each local solve; no parameter changed). Earlier sessions ran
`659e2fa` (25 Nov). Did the build change cause the failures?

## Test

Same nine seeds, same normal grids, same parameters (90 generations), same flatboi (from `ad0f864`), same measure; only
the GrowPatch binary differs. Both builds are the official prebuilt AppImages, pinned by archive release and checked by
SHA-256. One known-good seed on PHerc. 0490A as control. All 20 grows ran together on one 12-core machine.

| Scroll | Seed | 28 Nov evening (new build) | Old build `659e2fa` | New build `ad0f864`, rerun | New − old |
|---|---|---|---|---|---|
| PHerc. 0490A (control) | b490Ab | 0.930 (earlier session) | 0.939 | 0.915 | −0.024 |
| PHerc. 0257 | b257a | 0.455 | 0.448 | 0.498 | +0.050 |
| PHerc. 0257 | b257b | 0.585 | 0.701 | 0.565 | −0.136 |
| PHerc. 0257 | b257c | 0.289 | 0.310 | 0.296 | −0.014 |
| PHerc. 0358 | b358d | 0.352 | 0.363 | 0.375 | +0.012 |
| PHerc. 0358 | b358e | 0.706 | 0.740 | 0.589 | −0.151 |
| PHerc. 0358 | b358f | 0.540 | 0.525 | 0.500 | −0.025 |
| PHerc. 0490B | b490Bd | 0.293 | 0.282 | 0.304 | +0.022 |
| PHerc. 0490B | b490Be | 0.265 | 0.234 | 0.259 | +0.025 |
| PHerc. 0490B | b490Bf | 0.279 | 0.285 | 0.321 | +0.036 |

## Verdict by the rule written before the run

- Valid run: the control stays at 0.85 or more with both builds, 9 of 9 pairs complete.
- No seed reaches 0.75 with either build. Median difference new − old +0.012; repeat noise of the same build between two
  sessions 0.023 (median), up to 0.117 on one seed.
- **No effect.** The build is not why these grows fail. We stop looking at binaries; the limit is the seed and the region.
- The two best seeds (b257b, b358e) are a little better with the old build (0.70 and 0.74), still below 0.75. Two seeds
  are not a trend.

## What we change

- The build is now pinned and written in every note. Unpinned downloads made 28 Nov incomparable with earlier days
  until this test.
- Gemini's own grower meets the same wall on these three scrolls (`board-gemini.md`). Anatomy seeds followed by
  GrowPatch do not give a readable surface there; another way to choose the place is needed before more grows.

Colab cost of the test: 3.4 compute units (CPU slots of one L4 session, 88 minutes).
