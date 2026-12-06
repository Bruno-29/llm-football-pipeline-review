# Measuring LLMs as Reviewers of Football Machine Learning Pipelines

AI Measurement Science final project (DCC, UFMG, 2026). Paper: [`paper/main.pdf`](paper/main.pdf).
Poster: [`results/poster/poster.pdf`](results/poster/poster.pdf).

We plant verified defects (information leakage, label-construction errors, football-semantic errors)
in xG and VAEP pipelines that run on StatsBomb Open Data. Each defect has a one-line verified repair.
Eight LLM reviewers review both versions in fresh sessions. Two LLM judges label every review against
the verified reference. We measure detection of the defect and wrong claims on correct code.

## Quickstart (about 15 seconds, no API keys, no network)

Every raw review and judge label is committed, so all tables and figures of the paper can be rebuilt
offline:

```bash
uv sync                      # exact versions from uv.lock (Python 3.12)
./scripts/quickstart.sh      # tests + every table and figure + paper PDF (if tectonic is installed)
```

Expected output: `results/tables/paper_rates.csv` equals Table 3 of the paper,
`results/tables/hier_e8.txt` equals Table 4, and `paper/figures/*.pdf` are Figures 1-3. A rerun on the
same data writes byte-identical figures. Without `uv`: `pip install -r requirements.txt` and
`pip install -e .`, then run the module commands in the table below with `python -m`.

## Which script produces which result

| Paper item | Command | Output |
|---|---|---|
| Table 1 (core cases, verification) | `python -m football_review.cases` | `cases/packets/`, `cases/private/verification*.json` |
| Table 3 (rates by set and model) | `python -m football_review.paper_tables` | `results/tables/paper_rates.csv` |
| Section 4 critique numbers (E3, E5, probe) | `python -m football_review.paper_tables` | `results/tables/paper_critique.csv` |
| Section 4 reliability (run agreement) | `python -m football_review.paper_tables` | `results/tables/paper_consistency.csv` |
| Table 4 (E8 hierarchical models) | `python -m football_review.hier` | `results/tables/hier_e8*.csv`, `hier_e8.txt` |
| Figure 1 (capability profile) | `python -m football_review.profile` | `paper/figures/fig_profile_fable.pdf` |
| Figure 2 (hard mode) | `python -m football_review.poster_figs` | `paper/figures/fig_tells.pdf`, `fig_invent.pdf` |
| Figure 3 (critique vs memory) | `python -c "from football_review import poster_data as P; P.fig_insight()"` | `paper/figures/fig_insight.pdf` |
| Judge tie-break (88 disputed reviews) | committed file; `python -m football_review.tiebreak report` recounts disputes with all current labels (105 after later Groq reviews), `run` calls Claude | `results/tables/tiebreak_invalid_claims.json` |
| Poster | `./scripts/refresh_poster.sh` (needs Google Chrome for the PDF) | `results/poster/poster.pdf` |

All commands run with `uv run` from the repository root. `./scripts/refresh_poster.sh` runs all of them
in order. It is offline by default; `--judge` first labels any collected review that has no judge label
yet, which calls Claude.

## Full reproduction (new LLM calls)

Rerunning the collection reproduces the procedure, not the exact text: LLM sampling is not
deterministic. Order of steps:

```bash
uv run python -m football_review.data          # download pinned StatsBomb files (commit 4b73468) + checksums
uv run python -m football_review.prepare       # shots / events / SPADL action tables (data/cache/)
uv run python -m football_review.cases         # run, verify and render every case pair -> cases/packets/
uv run python -m football_review.e8 build      # hard-mode (E8) modules
uv run python -m football_review.run_model claude-opus-5-5 --sets core e8 short e6 e7 e4 probe e3e5
uv run python -m football_review.judge label --role final --model claude-fable-5-2   # repeat per role
./scripts/refresh_poster.sh
```

`run_model` runs every set for one model and is resumable: it skips reviews already saved with
transport status `ok`. Model ids are in `src/football_review/runner.py` (`ANALYSIS_MODELS`).

**Requirements for collection.**
- Claude models and judges: the `claude` CLI (Claude Code), logged in. It runs headless with no tools,
  no memory and no user instructions.
- Groq models (gpt-oss-20b, Qwen3.8 27B, gpt-oss-120b): `GROQ_API_KEY` in `.env` (free tier: 200k tokens
  per day per model, 8k tokens per minute).
- NVIDIA models (Gemma 4 31B, Nemotron 3 Ultra, Kimi K3.1 Pro): `NVIDIA_API_KEY`, `NVIDIA_API_KEY_2`,
  `NVIDIA_API_KEY_3` in `.env`.
- `.env` is git-ignored. Never commit keys.

**Runtime and cost.** Quickstart: about 15 s. Data download and preparation: a few minutes,
depending on the network, and about 0.5 GB on disk. Case construction and verification: minutes on a
laptop CPU. Collection: about 1,280 reviews, each from under a minute to a few minutes (Kimi about
80 s); the Groq models are limited by free-tier quotas and needed several daily budgets. Judging: about 2,500 judge calls. Total API cost was $0 (Claude subscription and free
tiers). No GPU is needed.

## Data

StatsBomb Open Data, pinned to commit `4b73468` (https://github.com/hudl/open-data): Bundesliga
2015/16 (34 matches), FIFA World Cup 2022 (64), UEFA Euro 2024 (51), and six matches of UEFA Women's
Euro 2025 for development only. `python -m football_review.data` downloads exactly these files and
checks them against `data/manifests/statsbomb_files.csv`. Raw event data is not committed. Data:
StatsBomb (Hudl), used under the StatsBomb Open Data licence.

## Repository structure

```text
configs/            study.yaml (protocol), freeze_record.json (model ids, packet hashes)
src/football_review/
  data.py           download + checksum StatsBomb files         (data processing)
  prepare.py        shots / events / SPADL tables               (data processing)
  labels.py         independent reference VAEP labels           (data processing)
  specs/            case definitions: xg.py, vaep.py (core), tier2.py (E4),
                    domain.py (E6), subtle.py (E7)              (item construction)
  cases.py          run + verify both versions, render packets  (item construction)
  e8.py, e3.py, e5.py, shortcrit.py, probe.py, extensions.py
                    builders for the extension sets             (item construction)
  runner.py         model adapters (Claude CLI, Groq, NVIDIA)   (collection)
  run_model.py      resumable per-model collection              (collection)
  judge.py          LLM judge with frozen prompt and rubric     (scoring)
  scoring.py, analysis.py   derived outcomes, agreement, bootstrap   (evaluation)
  hier.py           E8 hierarchical logistic models             (evaluation)
  profile.py, paper_tables.py   Figure 1, Table 3, critique and reliability tables
  poster_data.py, poster_figs.py   Figures 2-3 (paper PDF + poster SVG)  (visualisation)
  poster_texts.py, poster_ufmg.py  poster text and 60x90 cm PDF        (visualisation)
prompts/            review, judge and critique prompts (frozen)
cases/packets/      exactly what reviewers saw (neutral ids)
cases/private/      answer key and verification results
results/raw/<set>/  every raw review (JSON), including failed attempts
results/judge/<set>[__judge]/  every judge label (JSON)
results/annotations/  judge labels as CSV, one file per set and judge
results/tables/     paper tables;  results/poster/  poster and its figures
paper/              main.tex/pdf, references, figures, protocol_deviations.md (18 deviations),
                    extensions_preregistration.md, annotation_rubric.md, source_map.csv
scripts/            quickstart.sh, refresh_poster.sh, collection helpers
tests/              protocol, label reference, judge and analysis tests
```

Item sets (`results/raw/<set>`): `final` core, `ext_authority` E1, `ext_tier2` E4, `ext_domain` E6,
`ext_subtle` E7, `ext_buried` E8, `ext_limitations` / `ext_comparison` E3 / E5,
`ext_critique_short` E3s / E5s, `ext_probe` memory probe.

## Reproducibility notes

- Exact package versions: `uv.lock` and `requirements.txt` (exported from it). Pins that matter:
  `socceraction==1.5.3`, `numpy<2.3`, `pyarrow<18`, `multimethod<2`.
- Seeds: request order and E8 module order `20261124` (`runner.py`, `e8.py`), per-model order `7`
  (`run_model.py`), bootstrap `20261124` (`analysis.py`), train/test splits fixed in each case spec.
- Packets are frozen by SHA-256 in `cases/private/manifest.json`; tests check that no answer-key text
  reaches any prompt.
- All changes to the pre-registered plan are logged in `paper/protocol_deviations.md`.

## Code reuse and attribution

- VAEP labels and SPADL conversion follow Decroos et al. (KDD 2019) and use socceraction 1.5.3
  (MIT licence, https://github.com/ML-KULeuven/socceraction). Our reference labels in `labels.py` are an
  independent implementation because socceraction 1.5.3 does not count StatsBomb own goals.
- The xT text in the E5 critique packet is from Karun Singh's blog post; xT is not implemented in code.
- No other third-party code is copied. Case pipelines are original and use scikit-learn models.

## Limitations

Pilot scale (16 defect pairs, 2 decoys, one paper per critique task, 2-3 runs per cell); defect
family and football model are confounded; judges and two reviewers are Claude models; Claude helped
build the cases; few human checks. See Section 5 of the paper.
