#!/bin/zsh
# One Fable judging process per set (6 workers), repeating until STOP_JUDGE exists.
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
role=$1
while [[ ! -f results/raw/STOP_JUDGE ]]; do
  uv run python - > /dev/null 2>&1 <<PY
from football_review.judge import label_all
label_all("$role", workers=6, model="claude-fable-5-2")
PY
  sleep 60
done
