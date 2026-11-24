#!/bin/zsh
# Keep judging new reviews: Fable on everything, Sonnet on a fixed 25% hash sample (deviation 15).
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
while [[ ! -f results/raw/STOP_JUDGE ]]; do
  for role in final ext_buried ext_domain ext_subtle ext_tier2; do
    uv run python -m football_review.judge label --role $role --model claude-fable-5-2 > /dev/null 2>&1
    uv run python -m football_review.judge label --role $role --sample-only > /dev/null 2>&1
  done
  uv run python - > /dev/null 2>&1 <<PY
from football_review import shortcrit, e3, e5, probe
shortcrit.judge('claude-fable-5-2'); shortcrit.judge()
e5.judge('claude-fable-5-2'); e5.judge(); e3.judge(); probe.judge('claude-fable-5-2'); probe.judge()
PY
  date; sleep 120
done
