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
