#!/bin/zsh
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
while [[ ! -f results/raw/STOP_JUDGE ]]; do
  uv run python - > /dev/null 2>&1 <<PY
from football_review.judge import label_all
label_all("ext_buried_mitig", workers=6, model="claude-fable-5-2")
PY
  sleep 60
done
