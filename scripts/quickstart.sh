#!/bin/zsh
# Quickstart: reproduce every table and figure of the paper from the saved reviews and judge labels.
# No API keys, no network, no LLM calls. About 2-3 minutes on a laptop.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv > /dev/null || { echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
echo "== install pinned environment (uv.lock)"; uv sync --quiet
echo "== tests";                                uv run pytest -q
echo "== rebuild tables and figures";           ./scripts/refresh_poster.sh
if command -v tectonic > /dev/null; then
  echo "== compile paper"; (cd paper && tectonic -X compile main.tex > /dev/null) && echo "paper/main.pdf"
else
  echo "== tectonic not found: skipped paper/main.pdf (install: brew install tectonic)"
fi
echo
echo "Check: results/tables/paper_rates.csv matches Table 3; results/tables/hier_e8.txt matches Table 4."
