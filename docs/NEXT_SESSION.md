# Prompt for the next session (paste into a new Claude Code session in this repo)

You are continuing an AI Measurement Science course project in
/Users/bruno/Documents/GitHub/llm-football-pipeline-review. Read `docs/STATUS.md`,
`paper/protocol_deviations.md` and `paper/extensions_preregistration.md` first.

**Deadline:** Thursday 2026-11-26 (poster + project). Confirm the exact time with Bruno.
**Goal for this session:** increase coverage only (fill the empty cells of the poster heatmap), then
refresh the poster. Do NOT rerun experiments that already have data and do NOT add new experiments
unless Bruno asks. Quick wins only.

## Current state (2026-11-25 03:50)
- Poster (final, UFMG template): `results/poster/poster.pdf`, built by `scripts/refresh_poster.sh`
  (rebuilds judge CSVs, profile, hierarchical model, figures, texts and PDF from saved data; no reviewer calls).
  The script hides errors: if a figure looks stale, run `uv run python -W ignore -m football_review.profile`
  by hand to see the traceback.
- **Heatmap complete: all 8 models x 7 cells filled** (PR #22). Groq cells rest on small n
  (Decoys 5-6, critique 3, buried 5-12); they are reported as measured.
- Groq jobs (`scripts/groq_decoys_first.sh <model>`): ran the 6 E4 decoy reviews first, then resume
  `run_model <model> --sets short e6 e4 e8 e7`. They keep adding E6/E4/E8/E7 reviews (raising n only).
  Free-tier daily budget is the bottleneck; reviews that hit 429s for ~45 min are saved `failed` and
  are retried by rerunning the same command (only failed/missing reviews run).
- At 03:50: gpt-oss-120b finished E6 (18) and is on E4; gpt-oss-20b E6 11/18, Qwen3.8 16/18.
  Failed (429, to retry by rerunning): P-07b473 r1/r3, P-55f7fa r2, P-6f81d1 r2 (all gpt-oss-20b, E6).
- Heatmap rule (`profile.cell_shown` / `n_shown`): cell drawn with >=5 reviews (>=3 for critique);
  model row with >=4 drawn cells. Rows shrink when >6 models so the results column fits one page.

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
