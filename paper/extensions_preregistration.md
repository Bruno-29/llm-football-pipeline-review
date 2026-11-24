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

**Items.** The 48 responses of the human validation sample. Each is judged once more in a
fresh session with the frozen judge prompt.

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
