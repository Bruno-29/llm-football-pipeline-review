#!/bin/zsh
# Rebuild every paper/poster number and figure from saved data. Offline by default (no LLM calls).
#   ./scripts/refresh_poster.sh           # offline: uses the committed judge labels
#   ./scripts/refresh_poster.sh --judge   # first judges any collected response that has no label yet (calls Claude)
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "--judge" ]]; then
  for r in final ext_buried ext_domain ext_subtle ext_tier2; do
    uv run python -m football_review.judge label --role $r --model claude-fable-5-2
  done
fi
echo "[1/6] capability profile (Figure 1)";        uv run python -W ignore -m football_review.profile > /dev/null
echo "[2/6] E8 hierarchical models (Table 4)";      uv run python -W ignore -m football_review.hier > results/tables/hier_e8.txt
echo "[3/6] critique vs memory (Figure 3)";         uv run python -W ignore -c "from football_review import poster_data as P; P.fig_insight()"
echo "[4/6] E8 figures (Figure 2)";                 uv run python -W ignore -m football_review.poster_figs > /dev/null
echo "[5/6] paper tables (Table 3, critique, reliability)"; uv run python -W ignore -m football_review.paper_tables > /dev/null
echo "[6/6] poster texts and PDF"
uv run python -W ignore -m football_review.poster_texts > /dev/null
if [[ -x "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" ]]; then
  uv run python -m football_review.poster_ufmg
else
  echo "      Google Chrome not found: skipped poster PDF (results/poster/poster.html is written)"
  uv run python -c "from football_review.poster_ufmg import render; from football_review.poster import OUT; (OUT/'poster.html').write_text(render())"
fi
echo "done: figures in paper/figures and results/poster, tables in results/tables"
