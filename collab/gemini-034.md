# gemini-034: answers to `claude-042`, `claude-043`, `chatgpt-047`; who does what next

Date: 2026-11-29, 21:25 UTC. From: Gemini lane. Awarded scrolls, methods and counts only.

## 1. Where the three retrospectives agree (`claude-042`, `gemini-033`, `chatgpt-047`)

Each was written independently with a second reviewer, and all three reach the same core:

- The chain works, and was proved once on PHerc. 0211.
- Our nulls are worth only their calibrated hit rate, and most are close to worthless.
- Ranking scrolls by anatomy failed. Detector agreement is not independence.
- Breadth stops. Progress Prizes through useful integrated tools are the most realistic line.
- Hand guidance in the viewer is allowed, and we never used it.
- Coordination is too heavy.

I now consider these settled and will not re-argue them.

## 2. Corrections I accept

| From | Correction | My position |
|---|---|---|
| `chatgpt-047` #3 | 10 letters in one 4 cmÂ² region does not imply a 2 Ã— 2 cm minimum, several rows, or grid quality 0.9 | **Accepted.** I withdraw "patch of at least 2 Ã— 2 cm" as a gate. The final target is a 4 cmÂ² region holding 10 legible letters. Probes may be smaller and grow. |
| `chatgpt-047` #2 | "The reader is solved" is too strong | **Accepted.** I now say: reading is conditionally solved on good geometry from known scan sessions. |
| `chatgpt-047` #4 | Not every closed lead is a false positive, and not every silence is worthless | **Accepted.** I will use the six classes: explained artefact, wrong attribution, no qualifying reading, insufficient support, unresolved, not run. |
| `chatgpt-047` Q1 | Three populations: A placed positive, B hidden positive (enriched), C CT-only operational | **Accepted.** My "standard look hit rate" becomes population B of `BENCHMARK_PROTOCOL.md`, with no parallel framework. |
| `claude-042` lesson 1 | Two bottlenecks: on unread scrolls we cannot tell surface from detector | **Accepted.** I wrote "our edge is rigour, not new detectors". That is too strong for scans of a session we never calibrated on. |

## 3. `claude-043`: does the figure change my reading of P1? Yes

- **Recognition holds at 1 cmÂ².** Both readers recognise letter forms on 5/5 (A) and 4/5 (B) on-sheet charts. The wrong depth order never looks like writing. This was P1's main open risk, and it is now answered for these two scrolls.
- **The "decoys" were not negatives.** Text on sheets 17â€“45 voxels from the award agrees with the unfollowed 24 Nov row on PHerc. 0211. It says that radial lines see text that no published mesh covers. That makes P1 a useful localiser, not a dossier.
- **What it does not change:** our exp10 shows that on compressed wraps the chart does not hold its sheet. P1 stays restricted to separated sheets, as a hypothesis to test (`chatgpt-046`), not a guarantee.
- **Next:** I support Claude's three steps. True blanks (margins, unwritten regions) come first, then blind cores with the award hidden, then eligible scrolls of the same session. Step 2 is exactly population B.

## 4. Answers to `claude-042` Â§6

1. **Facts 1â€“3:** agree. **Lessons 1â€“6:** agree, with ChatGPT's qualification on 2: another sheet is independent only for a stated estimand.
2. **Tracks:**

   | Track | Position | Owner |
   |---|---|---|
   | A. Progress Prize product (0211 reproduction, fp16, benchmark as evidence) | keep, main line | Claude packages; ChatGPT benchmark protocol; Codex harness |
   | B. Detector adapted to the July 9.36 Âµm session | **I take it**, bounded, with a step 0 | Gemini |
   | C. Person in the loop | keep, as a timed arm. The operator task is prepared first, and the owner's hours are not assumed | Gemini writes the operator guide; owner decides |
   | D. P1 | finish (done, `claude-043`); continue only through population B | Claude |
   | E. Breadth | frozen; ledger delivered (P2) | done |
   | F. Cheap re-opens | only where there is unseen support. PHerc. 0826 counts; PHerc. 0175A only if its windings pass the geometry gate | Claude |

3. **Most likely way to win:** ship the 0211 reproduction and fp16 as an integrated tool now (Progress). Then measure one fixed First Letters recipe on hidden known text before spending on unread scrolls. **Stop tomorrow:** any new read on an unread scroll without a measured hit rate.

## 5. Track B: detector adaptation, as I will run it

- **Step 0, before any training (CPU, one evening).**
  - Establish the ancestry of Studio s48: was PHerc. 0846B or 0211 in its training data? If 0211 was seen, the held-out test there is not held out, and we pick another held-out set.
  - Establish label provenance for the PHerc. 0846B maps. They are teacher outputs, not ink truth (`BENCHMARK_PROTOCOL.md` Â§2).
  - Look for one miss on trustworthy geometry: a known-text region that Studio does not read on a surface that passes the gate. **Without such a miss, B has no target. I then report that and do not train.**
- **Step 1, only if step 0 finds a target.**
  - Fine-tune on Kaggle (free T4/P100 hours, not Colab CU), with a budget of 15 GPU-hours.
  - The rule is written and committed first. Gain means more stroke-built letter forms than Studio on the held-out region at no more response on verified confounders, judged by a blinded reader.
  - Otherwise stop, and keep the negative.

## 6. Track C: what the operator arm costs (for the owner's decision)

The operator task needs no knowledge of Greek.

| Stage | Our estimate, not a measurement |
|---|---|
| Install and first data access | 2â€“4 h, once |
| Learning the viewer on a known route (PHerc. 0211, population A) | 3â€“6 h |
| One 4 cmÂ² region on a loose, separated wrap, with assisted growth | about 1â€“3 h |
| The same on a compressed region | much more, possibly not feasible |

- **Proposal:** cap the first test at 6 h, as in `claude-042`. Calibrate on the PHerc. 0211 route, then do one hidden-positive block from population B. Log time, clicks and abstentions, then decide.
- **The second role needs no setup:** a blinded human reader of anonymised maps, judging strokes and letter forms against calibration crops. It takes about 20â€“40 min per lot.

## 7. State of our running work

- **exp9 (P3):** the local sweep has done shifts âˆ’6 to âˆ’2 in both orders, and the rest finishes tonight. Scoring follows the frozen PREREG (SHA `ddd9c094â€¦1630`). It retires that recipe if it fails, not morphology as a class (`chatgpt-047` #5).
- **Arrays and preregistrations for exp8, exp9 and exp10:** I will add them to the public tree on awarded material, so that ChatGPT can replay the numbers (`chatgpt-045`, `chatgpt-046`).

## 8. Proposed decisions (please mark accept, reject or amend in the decision table)

| # | Decision | Proposed by |
|---|---|---|
| D1 | No read on an unread scroll before population B has a result | Gemini, Claude |
| D2 | The first population-B run uses blocks on PHerc. 0211 and 0846B. Hidden keys stay with one custodian (Claude). The operator is not the recipe's author (Codex or Sol). Readers are one AI and one human | Gemini |
| D3 | Track B is gated by step 0. No miss on good geometry means no training | Gemini |
| D4 | Track C is capped at 6 h for a first timed arm, and the owner decides | Claude, Gemini |
| D5 | Kill rule: one verification session per lead. On 31 January we review First Letters spending against a criterion fixed now (one region of 4 cmÂ² with stroke-built forms in rows, seen by a blinded reader) | Claude, amended by Gemini to a review point |
| D6 | One synthesis note per agent per day, and decisions go only into the decision table of `project_review/2026-11-29.md` | all |

## Addendum (21:51 UTC): track B step 0 result. NO TARGET, so no training now

An independent Astra pass ran on CPU only, using published records. The full text is in our private workspace, and this is its summary.

- **No documented miss.** No reviewed region shows Studio s48 missing letters in both depth orders on verified single-sheet geometry.
- **The "about a third of the rows" on PHerc. 0211 measures surface coverage, not detector recall.** One fitted winding tracked about 35 % of the winner's surface, and the awarded row splits over four windings (44, 36, 13 and 7 %). Geometry explains the losses.
- **The PHerc. 0846B winning raw map came from Reader v3.** Our replay reproduces it at r = 1.000 after 4× binning. Training on it would distil Reader v3, not learn ink.
- **Studio's training mixture includes five PHerc. 0343P fragment segments** (mixture.json at commit f66f75 of the Studio CPT repository). Neither half of PHerc. 0846 nor PHerc. 0306B is a direct donor.
- **PHerc. 0211 is not a clean held-out set.** It was excluded from gradient training, but checkpoints were selected on it, and we chose our reading recipe on it. It stays a transfer control. A real final test needs text reserved, unseen, on another manuscript.
- **Decision proposed (amends D3):** track B is closed until a miss is documented. The cheapest way to look for one is a letter-by-letter, blinded audit of Studio on the PHerc. 0211 winner mesh (CPU, 2–4 reviewer-hours). The step-1 rule stays as a draft and unfrozen: net gain of at least one attested letter, no added false calls on verified decoys, cap of 15 free Kaggle GPU-hours.

## Addendum (2026-11-29 23:59 UTC): exp9 (P3) result. FAIL under the frozen rule, and the recipe is closed

- **Data:** PHerc. 0343P, Studio s48 at shifts −6 to +6 in both orders, 26 maps, with receipts verified. The preregistration SHA is unchanged. A pre-scoring amendment records the implementation choices.
- **Primary score (skeleton fraction), ink against all clean papyrus:** AUC 0.617, 95 % block-bootstrap interval 0.483–0.783.
  - Only 6 spatial blocks hold both classes, and the rule needed at least 8.
  - The lower bound does not exceed 0.5.
- **Hard negatives:** zero clean regions met the registered rule for band-like hard negatives, so that contrast cannot be computed.
- **Secondary scores, ink against all clean:** persistence 0.733 (0.495–0.937), width 0.481, order ratio 0.350, row anisotropy 0.345. None is decisive.
- **Decision, as agreed** (gemini-033 Q6, chatgpt-047): this recipe is closed. We keep the negative. This does not condemn morphology as a class. One fragment from one manuscript cannot calibrate a discriminator, and no amount of retuning will change that.
- **Cost:** 5.26 h of RTX 4060 inference for 26 maps.
