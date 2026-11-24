# Prompt for the next session (paste into a new Claude Code session in this repo)

You are continuing an AI Measurement Science course project in
/Users/bruno/Documents/GitHub/llm-football-pipeline-review. Read `docs/STATUS.md`,
`paper/protocol_deviations.md` and `paper/extensions_preregistration.md` first.

**Deadline:** Thursday 2026-11-26 (poster + project). Confirm the exact time with Bruno.
**Goal for this session:** increase coverage only (fill the empty cells of the poster heatmap), then
refresh the poster. Do NOT rerun experiments that already have data and do NOT add new experiments
unless Bruno asks. Quick wins only.

## Current state (2026-11-24 17:35)
- Poster (final, UFMG template): `results/poster/poster.pdf`, built by `scripts/refresh_poster.sh`
  (rebuilds judge CSVs, profile, hierarchical model, figures, texts and PDF from saved data; no reviewer calls).
  Renderer: `src/football_review/poster_ufmg.py`; texts: `poster_texts.py`; heatmap: `profile.py`;
  charts: `poster_figs.py`, `poster_data.fig_insight`.
- Complete rows: Gemma 4 31B, Kimi K3.1 Pro, Claude Haiku 5.5, Claude Opus 5.5.
- Empty cells: Nemotron 3 Ultra → Decoys (E4 running); Groq gpt-oss-20b, Qwen3.8 27B, gpt-oss-120b →
  Football semantics (E6), Decoys (E4), Paper limitations / Critical insight (short critique `ext_critique_short`).
  The heatmap shows only models with ≥4 measured cells; the others appear in one sentence under it
  (`sparse_line` in `poster_texts.py`). Once Groq models reach ≥4 cells they enter the heatmap automatically.

## Background jobs (may still be running; check with `ps -ax | grep -E "run_model|judge_"`)
- `python -m football_review.run_model <model> --sets ...` per model (resumable; skips saved reviews).
  Groq models were restarted with `--sets short e6 e4 e8 e7` so empty cells fill first.
  Logs: `results/raw/run_<model>.log`.
- Judges: `scripts/judge_loop.sh` and `scripts/judge_fast.sh <role>` (Fable labels everything,
  Sonnet a 25% sample). Stop all judging loops with `touch results/raw/STOP_JUDGE`.
- If the Mac slept, processes may hang: kill and restart the same commands (they resume).

## Known limits / gotchas
- Groq free tier: 200k tokens/day/model and 8k tokens/min (Qwen3.8 also 1k output tokens/min);
  429 waits are automatic. E3/E5 full papers do not fit Groq (use the short critique only).
- NVIDIA API (keys in `.env`, git-ignored): Gemma 4 31B, Nemotron 3 Ultra (thinking), Kimi K3.1 Pro
  (reasoning_effort low). gpt-oss is retired on NVIDIA.
- Claude reviewers/judges run via headless `claude -p` on the logged-in Team account.
- Commits: work on branch `extensions`, open a PR to `main` with `gh` (account Bruno-29), merge it.
  No attribution lines in commits/PRs. Run tests with `set -o pipefail; uv run pytest -q`.
- Keep wording on the poster large and simple; no small captions; blank cells instead of "not run".

## Steps
1. Check job health and per-model coverage:
   `uv run python -W ignore -m football_review.profile` then inspect `results/poster/profile_fable.json`.
2. Restart any stalled job; when cells fill, run `scripts/refresh_poster.sh`, look at the PDF,
   commit on `extensions`, PR + merge.
3. Report coverage per model and what is still missing to Bruno; do not invent numbers.
