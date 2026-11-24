#!/bin/zsh
# Run every extension on the three Groq models (3 runs each), then judge with both judges.
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
G="groq-gpt-oss-20b groq-qwen3.8-27b groq-gpt-oss-120b"
uv run python - <<PY
from football_review import extensions as X, e3, e5, probe
from football_review.runner import GROQ_MODELS
for role in [X.E6_ROLE, X.E7_ROLE, X.E4_ROLE]:
    X.run_e4(models=GROQ_MODELS, workers=3, role=role)
e3.run(GROQ_MODELS, 3)
e5.run(GROQ_MODELS, 3)
probe.run(GROQ_MODELS, 3)
PY
for role in ext_domain ext_subtle ext_tier2; do
  uv run python -m football_review.judge label --role $role
  uv run python -m football_review.judge label --role $role --model claude-fable-5-2
done
uv run python -m football_review.e3 judge
uv run python -m football_review.e5 judge
uv run python -m football_review.e5 judge --model claude-fable-5-2
uv run python -m football_review.probe judge
uv run python -m football_review.probe judge --model claude-fable-5-2
echo GROQ-EXTENSIONS-DONE
