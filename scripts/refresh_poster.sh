#!/bin/zsh
# Rebuild every poster number and figure from saved data (no reviewer calls).
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
for r in final ext_buried ext_domain ext_subtle ext_tier2; do
  uv run python -m football_review.judge label --role $r --model claude-fable-5-2 > /dev/null 2>&1
done
uv run python -W ignore -m football_review.profile > /dev/null
uv run python -W ignore -m football_review.hier > results/tables/hier_e8.txt
uv run python -W ignore -c "from football_review import poster_data as P; P.fig_insight()"
uv run python -W ignore -m football_review.poster_texts
uv run python -W ignore -m football_review.poster_figs
uv run python -m football_review.poster_ufmg
