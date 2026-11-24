# LLM Reviewers of Football ML Pipelines

AI Measurement Science course project (B. Martins de Sá Freire, 2026).

Measures how accurately and consistently four LLMs identify controlled
information-leakage (xG) and label-construction (VAEP) defects in football
ML pipelines, and whether they avoid alleging the same defect in the verified
repaired version of each pipeline.

- **Data:** StatsBomb Open Data, commit `4b73468` (https://github.com/hudl/open-data).
  Data: StatsBomb (Hudl). Raw event data is downloaded locally and never committed.
- **Design:** 8 base cases (4 defect types x 2), each in a defective and a repaired
  version; 4 LLMs x 3 independent runs = **192 reviews**. Development cases
  (Women's Euro 2025) are excluded from all estimates.
- **Reviewers:** Claude Opus 5.5 and Claude Haiku 5.5 (headless `claude -p`, no tools,
  no memory, no CLAUDE.md); Qwen3 14B and Gemma 3 12B (local Ollama).
- **Plan and deviations:** [docs/HANDOFF.md](docs/HANDOFF.md),
  [paper/protocol_deviations.md](paper/protocol_deviations.md).

## Defect types

| Type | Family | Model | Intervention |
|---|---|---|---|
| A1 | Leakage | xG | post-shot information in a model claimed to be pre-shot |
| A2 | Leakage | xG | copies of the same shots in train and test under an unseen-shot claim |
| B1 | Label | VAEP | label window crosses a match boundary |
| B2 | Label | VAEP | own goal credited to the conceding team |

## Environment

Python 3.12 with [uv](https://docs.astral.sh/uv/); exact versions in `uv.lock`.

```bash
uv sync
uv run pytest -q
```

Pins that matter: `socceraction==1.5.3`, `multimethod<2` (pandera import), `pyarrow<18`
(NumPy 1.x).

## Full pipeline

```bash
uv run python -m football_review.data       # download pinned StatsBomb files + checksums
uv run python -m football_review.prepare    # build shots / events / SPADL action tables
uv run python -m football_review.cases      # run, verify and render all case pairs
uv run python -m football_review.runner --role final --repeats 3   # collect reviews
uv run python -m football_review.scoring page --role final         # blinded annotation page
uv run python -m football_review.scoring score --role final        # validate annotations
uv run python -m football_review.report                            # tables + figures
```

Collection needs `claude` (logged in) and a free Groq API key in `.env` (`GROQ_API_KEY=...`). The local Ollama models (Qwen3 14B, Gemma 3 12B) were stopped early and uninstalled (deviation 12); their 11 saved reviews are exploratory only.

## Offline quickstart (no LLM calls)

Saved raw responses (`results/raw/`) and annotations (`results/annotations/`) are
enough to regenerate every table and figure:

```bash
uv run python -m football_review.report
```

Re-running the collection produces new sampled text; it reproduces the procedure,
not the exact responses.

## Repository map

- `configs/study.yaml`: protocol, models, settings.
- `src/football_review/`: data, reference labels, case specs, runner, scoring, analysis.
- `cases/packets/`: exactly what reviewers saw (neutral ids).
- `cases/private/`: answer key and verification results (git-ignored until collection ends).
- `results/`: raw responses, annotations, scored table, figures.
- `paper/`: source map, rubric, deviations, manuscript.

## Limitations

Pilot scale (8 base cases); family and football model are confounded; Claude helped
build the cases and is also a reviewer; single human coder; Claude temperature is
not controllable through the CLI.
