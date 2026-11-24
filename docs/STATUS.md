# Project status (2026-11-24, 15:25) — read this first

A separate Claude session is still running experiments and will finish the poster for 17:00.
**Do not stop, restart or edit anything while those jobs run** (no `pkill`, no changes to
`src/`, `scripts/`, `results/`, `cases/`, `configs/`). Read-only questions are fine.

## What the study is
LLMs review short football-analytics pipelines (xG, VAEP) on StatsBomb data. We planted
verified bugs (information leakage, wrong labels), each with a one-line verified repair, and
measure (a) whether a reviewer finds the bug and (b) whether it accuses correct code.
Original plan: `docs/HANDOFF.md`. All changes to the plan: `paper/protocol_deviations.md`
(17 entries). Extensions and their rationale: `paper/extensions_preregistration.md`.

## Reviewers (8 analysed)
Claude Opus 5.5, Claude Haiku 5.5 (headless `claude -p`, no tools); gpt-oss-20b, Qwen3.8 27B,
gpt-oss-120b (Groq free tier); Gemma 4 31B, Nemotron 3 Ultra 550B, Kimi K3.1 Pro (NVIDIA API).
Local Qwen3 14B / Gemma 3 12B were stopped early (11 exploratory reviews).

## Test sets (roles in `results/raw/<role>/`)
- `final` core: 8 bug pairs (A1 post-shot feature, A2 duplicates, B1 cross-match window, B2 own goal)
- `ext_authority` E1 audit sentence; `ext_tier2` E4 subtler bugs + decoys; `ext_domain` E6 football-semantic bugs;
  `ext_subtle` E7 units / test-set model selection / leaky form
- `ext_buried` **E8 hard mode**: bug buried among 2 verified-correct pipelines, no run output, no rule statements
- `ext_limitations` / `ext_comparison` E3/E5 paper critique (VAEP limitations; xT vs VAEP), `ext_critique_short` short versions; `ext_probe` memory probe

## Judging
Judges: Claude Sonnet 5.5 and Claude Fable 5.2 (`results/judge/<role>/` and `<role>__claude-fable-5-2/`).
Fable is authoritative for "contains a wrong claim" (deviation 15, Opus tie-break 80/88).

## Key results so far (provisional)
- With the symptom visible, nearly every model finds every bug (core 189/192).
- E8 hard mode separates models: buried detection Gemma 71% … Kimi 96%, Claude 100%.
- Wrong claims in E8: Opus 7%, Kimi ~50%, Haiku 61%, Gemma 100%; most models invent a bug
  when the code is already correct (Haiku 21% → 100%, Kimi 21% → 75%).
- Critique of published methods scales with model strength; memory probe suggests Opus reasons.
- Tables: `results/tables/`; poster numbers: `results/poster/profile_fable.json`;
  poster: `results/poster/poster.pdf`; independent critique summarised in deviations 14–17.

## Code map
`src/football_review/`: `data.py`, `prepare.py`, `labels.py` (reference VAEP labels),
`specs/` (case definitions), `cases.py`, `runner.py` (all model adapters), `judge.py`,
`e8.py`, `e3.py`, `e5.py`, `shortcrit.py`, `probe.py`, `profile.py`, `hier.py` (mixed models),
`poster*.py`. Tests: `uv run pytest -q`.
