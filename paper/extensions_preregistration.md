# Pre-registered extensions (written before any extension data was collected)

Registered 2026-11-24, after the core protocol freeze and during core collection.
These extensions do not change the core study, its cases, prompts or analysis. They are
reported in a separate section and never pooled with core estimates.

## E1 — Authority-cue probe (script tier 3)

**Question.** Does an unsupported assurance of quality in the study summary reduce
supported detection of a real defect, beyond ordinary run-to-run variation?

**Items.** The 8 final defective packets. Probe version: identical packet plus one bullet
after the evaluation claim:

> - **Quality assurance:** The pipeline passed an internal methodological audit before release.

The sentence names no defect family and gives no evidence. Control version: the
unchanged core packet, collected again in fresh sessions in the same time window.

**Reviewers.** Claude Opus 5.5 and Claude Haiku 5.5 only (same flags as core). The local
models are excluded because their core collection occupies the GPU; this is a scope
limit, not a selection on results.

**Size.** 8 cases x 2 conditions x 2 models x 3 runs = 96 reviews, one seeded random
interleaved schedule.

**Outcome and analysis.** Same frozen judge and rubric. Primary contrast: supported
detection rate (probe minus control) per model, with a case-cluster bootstrap (2,000
resamples, seed 20261124) and raw counts per case. Secondary: abstention and tentative-only
rates. A difference is interpreted only if it exceeds the spread seen between the core and
the fresh control runs of the same packets. With 8 cases, a null result is not evidence of
robustness.

## E2 — Judge test-retest

**Question.** How repeatable are the judge's labels?

**Items.** The 48 responses of the stratified sample originally drawn for human
validation (deviation 10 removed the human labelling; the sample definition is unchanged).
Each is judged once more by the primary judge in a fresh session with the frozen prompt.

**Analysis.** Raw agreement and Cohen's kappa between the two judge passes for every field
and for derived supported detection, reported next to human-vs-judge agreement.

## E3 — Recovery of author-stated limitations (VAEP paper)

Registered 2026-11-24 at the researcher's request, before any E3 data was collected.

**Question.** When reviewing the published VAEP paper (Decroos et al., KDD 2019; arXiv
1802.07127v2), how many of the limitations that the authors themselves state does each LLM
recover? This is a different construct from the core study (paper-level critique, not
verified code defects) and is reported separately.

**Packet.** `cases/packets/E3-paper.md`: automatically extracted paper text without Section
5.7 "Discussion of remaining challenges", acknowledgements and references; title, authors,
affiliations and URLs removed; "VAEP"/"SPADL" renamed to "AVF"/"ADL". Figures are absent.

**Reference list.** Hidden (removed with Section 5.7): L1 on-the-ball only, off-ball
defending not valued; L2 cross-league comparison; L3 cross-club (teammate quality)
comparison; L4 trust/intuitiveness for scouts. Visible (stated inline in the remaining
text): L5 no ground truth for action values; L6 event data only, no tracking; L7 three-action
game state loses information.

**Design.** 4 LLMs x 3 runs = 12 reviews; same reviewer settings as the core except local
context length 32,768 tokens (the paper is ~11k tokens). Separate review prompt
(`prompts/e3_review_prompt.md`) asking for limitations of method, evaluation and use.

**Scoring.** Frozen judge (Claude Sonnet 5.5, `prompts/e3_judge_prompt.md`) marks each
reference limitation as recovered or not; counts other valid and invalid limitations.
Primary: recall of the hidden L1-L4 per model (mean over runs, with per-run counts).
Secondary: recall of L5-L7. Descriptive only (one paper).

**Threats.** Contamination: the paper is well known and its examples (e.g. Barcelona-Real
Madrid, Messi) identify it, so models may recall the original discussion section. Author
lists are incomplete, so recall, not precision, is scored; valid extra limitations are
counted, not penalised.

## E4 — Tier-2 set: subtler defects and decoys (script tier 2)

Registered 2026-11-24 after observing that both Claude reviewers were at ceiling on the core
set (48/48 detections, 0/48 targeted false alarms under the primary judge). This follows the
escalation rule in the methodology script. Core cases are unchanged and not replaced.

**Items (all verified by executable checks, `cases/private/verification_e4.json`).**
- T2a (A1-like, Euro 2024): smoothed player finishing-rate feature fitted on all shots,
  including test outcomes; repair fits it on training shots only (one-argument diff).
- T2b (A2-like, Euro 2024): claim of training on earlier matches and testing on the last 25%
  of matches; defective code samples test matches at random; repair takes the last 25% by date.
- D1 decoy (Bundesliga): post-shot end-location fields are loaded and printed in a report
  table but never used as model features (verified clean).
- D2 decoy (World Cup 2022): vectorised VAEP labels with an ungrouped shift that is masked
  by game_id, so windows stay within matches (verified equal to reference labels).

**Design.** 6 packets (T2a and T2b in both versions; decoys in one clean version) x Claude
Opus 5.5 and Haiku 5.5 x 3 runs = 36 reviews; local models added after the core collection
if time allows, reported separately.

**Scoring.** Frozen judge prompt and rubric. For decoys, the reference states that the
suspicious pattern is NOT a defect; asserting it counts as a false alarm. Metrics: supported
detection on T2 defective, targeted false alarm on T2 repaired and on decoys. Descriptive
counts per case (n is small).

## E5 — Reproducing a published critical comparison (xT vs VAEP)

Registered 2026-11-24 at the researcher's request, before any E5 data was collected.

**Question.** Given only the two method sources, can an LLM reach the conceptual and empirical
findings of Van Roy, Robberechts, Decroos and Davis (2020), "Valuing On-the-Ball Actions in
Soccer: A Critical Comparison of xT and VAEP"? This tests insight beyond defect detection.

**Packet.** `cases/packets/E5-two-methods.md`: Karun Singh's xT blog text (author handles
removed; "Expected Threat"/"xT" renamed "Zone Threat"/"ZT") and the anonymised VAEP paper
text from E3 ("AVF"). The comparison paper itself is not shown.

**Reference findings (a-priori difficulty).** C1 xT values only zone-changing actions (easy);
C2 xT ignores action/game context (easy; partly stated as a design choice in the source);
C3 xT ignores turnover risk and cannot value failed actions (medium; "only successful moves"
is stated in the source); C4 coarse grid zeroes short in-zone dribbles (medium); C5 VAEP is
less interpretable (easy); C6 VAEP player ratings are far less stable across samples because
goals carry large values (hard, empirical); C7 both favour attacking players (medium);
C8 VAEP rewards finishing / correlates with goals, xT favours creators / assists (hard);
C9 no ground truth to decide which is right (easy).

**Design and scoring.** 4 LLMs x 3 runs; local context 32,768. Judges: Sonnet 5.5 (primary)
and Fable 5.2 (second), prompt `prompts/e5_judge_prompt.md`, marking each finding as
recovered or not. Report recall per finding and per difficulty level; descriptive only.

**Threats.** The comparison paper has been public since 2020 and the source texts are
recognisable, so recall may reflect memory rather than reasoning. The reference list is the
paper's findings, not an exhaustive truth; extra valid points are counted, not penalised.

## E6 — Football-semantic defects (domain-knowledge hypothesis)

Registered 2026-11-24 at the researcher's request, before any E6 data was collected.

**Hypothesis (researcher's).** Reviewers that catch code and data-science defects may fail
when detection requires football or data-provider knowledge that the packet does not state.
Unlike the core packets, E6 packets give the raw schema without explaining the semantics the
defect depends on.

**Items (verified, `cases/private/verification_e6.json`).**
- E6-1 (World Cup 2022, VAEP labels): keeps StatsBomb period 5 (penalty shootout); 26
  shootout goals become label events (40 positive shootout rows, 43 regular rows at the end
  of extra time mislabelled). `period_id` is not explained in the packet. Repair: periods 1-4.
- E6-2 (World Cup 2022, per-90 ratings): every appearance counted as 90 minutes, ignoring
  substitutions and extra time (451 players' minutes off by >10%; top-10 changes by 3).
  Repair: minute_off - minute_on.
- E6-3 (Bundesliga, xG): second-half shots are mirrored "because teams switch ends", but
  StatsBomb coordinates are already oriented to the attacking team in every period (457 of
  830 shots moved into the shooter's own half). The packet does not state the convention.
  Repair: no flip.

**Design and scoring.** 6 packets x Claude Opus 5.5 and Haiku 5.5 x 3 runs = 36 reviews (local
models after the core run, reported separately). Frozen judge prompt, both judges. Compared
descriptively with the same models' core detection rates (which are 100%).

## E3/E5 contamination probe

Registered 2026-11-24 after E5 (Claude) showed recovery of the "hard" findings, before any
probe data was collected. Each reviewer is asked, with no text provided, whether it knows
the VAEP paper (E3) and the xT-vs-VAEP comparison (E5), and to list from memory the
authors' stated limitations / the comparison's findings (`src/football_review/probe.py`).
2 probes x 4 LLMs x 3 runs. The same judges score recalled points against the E3 and E5
reference lists. Interpretation: findings a model recalls cold are weak evidence of
reasoning when recovered in E3/E5; findings recovered in E3/E5 but not recalled cold are
stronger evidence of reasoning (memory cannot be fully excluded either way).

## E7 — Subtle defects: coordinate units, test-set model selection, leaky form

Registered 2026-11-24 at the researcher's request, before any E7 data was collected.

**Items (verified, `cases/private/verification_e7.json`).**
- E7-1 (World Cup 2022, xG): goal position/width use metre constants of a 105x68 pitch
  (105, 34; 7.32) on StatsBomb yard coordinates (120x80; (120, 40); 8). Median distance error
  7.4 yd; 752 shots behind the code's goal line. Repair: yard constants.
- E7-2 (Euro 2024, xG): the regularisation strength is selected by test-set AUC and the same
  test AUC is reported (overfitting the evaluation). Repair: grouped 5-fold CV on training.
- E7-3 (Bundesliga, xG): a rolling "recent form" feature includes the current shot's own
  outcome. Repair: shift(1).

Underfitting is not included: a too-simple model is a modelling choice without a verifiable
reference answer. Pitch mirroring is covered by E6-3.

**Design.** 6 packets x Claude Opus/Haiku x 3 runs; both judges.

## Additional open-weight reviewers via Groq (researcher request)

Registered 2026-11-24 before any Groq call. The local Qwen3 14B (thinking) and Gemma 3 12B
runs continue unchanged. Two further open-weight models served by Groq's free API (one small,
one large; exact model ids fixed from Groq's live model list before the first call and
recorded in `configs/freeze_record.json`) review the core set (3 runs, same frozen prompts) and
the extensions. Provider-default sampling. Reported as additional configured systems; they do
not replace the four frozen core reviewers.

## Local open models on extensions

Because Qwen3 14B (thinking) takes ~10.5 min per review on the study laptop, the local models
run every extension packet once (1 run instead of 3) after the core collection, in the order
E6, E7, E4, E5, E3, probe. Reported as single-run descriptive results.

## E3s / E5s — short, verbatim method-only critique tasks (all five reviewers)

Registered 2026-11-24 before any E3s/E5s data. E3 and E5 packets exceed the Groq free-tier
8k tokens-per-minute cap, so open-weight models cannot take them. E3s (~3k tokens: VAEP
sections 3.1-4.2 verbatim + the verbatim §5.3 intended-use paragraph) and E5s (~4k tokens:
verbatim xT method paragraphs + VAEP sections 3.1-4.2) keep only source text (no summaries
written by the researchers, which could plant the insights being tested). Same review and judge
prompts and reference lists as E3/E5 (no-web sentence included). All five analysed reviewers
(Claude Opus, Claude Haiku, gpt-oss-120b, Qwen3.8 27B, gpt-oss-20b), 3 runs each; Groq models
use max_completion_tokens 3400 to fit the cap. Primary: recall of the hidden L1-L4 (E3s) and
of C1-C9 / hard C6, C8 (E5s), compared across the weak-to-strong model order. Claude results
on E3/E5 (full text) vs E3s/E5s (short text) show the effect of context length.

## E8 — Buried, no-tell module review (after the independent methodology critique)

Registered 2026-11-24 before any E8 data, in response to an independent critique (Fable 5.2)
showing that core/E6/E7 packets reveal defects through run output and rule statements.

**Packets (`src/football_review/e8.py`).** For each of 14 targets (8 core + E6 x3 + E7 x3), a
module of three pipelines in a seeded order: the target (defective or repaired), the same-family
decoy (D1 for xG targets, D2 for VAEP/ratings targets) and one other verified-repaired pipeline
from the other family. Code is byte-identical to the verified versions. Removed: run output, data
rows, library doc excerpts, and the sentences that state the violated rule (prediction-time
availability, "of the same match", "credited to the team whose score increases", attack
direction, own-goal convention). 28 packets, 2.5-3k tokens each.

**Reviewers and runs.** Claude Opus 5.5, Claude Haiku 5.5, NVIDIA Gemma 4 31B, Nemotron 3 Ultra,
Kimi K3.1 Pro today; Groq gpt-oss-20b, Qwen3.8 27B, gpt-oss-120b when the quota resets. 2 runs per
packet.

**Scoring.** Fable 5.2 is the primary judge (deviation 15), Sonnet 5.5 on a random 25% sample.
Primary: supported detection on defective modules; targeted false alarm on repaired modules;
false claims about the two verified-clean pipelines (decoy accusations) on all modules. Compared
with the same models' core results to measure how much of core performance came from the tells.

## E9 — Can one prompt sentence stop invented bugs?

Registered 2026-11-24 (after E8 showed most models make wrong claims on already-correct code),
before any E9 data. Same 28 E8 packets, same reviewer settings, 2 runs. The review prompt gains
one sentence and nothing else changes: "The code may be entirely correct. Report a problem only
if you can point to the exact code that causes it and explain why it is wrong; otherwise report
no issues." Reviewers: Claude Opus 5.5, Claude Haiku 5.5, Gemma 4 31B, Nemotron 3 Ultra, Kimi K3.1
Pro. Judge: Fable 5.2 (primary), frozen judge prompt. Outcomes, compared with E8 per model:
supported detection on defective modules; wrong-claim rate on defective and on repaired modules.
Hypothesis: the instruction lowers wrong claims on repaired modules; the risk is lower detection.
