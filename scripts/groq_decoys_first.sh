#!/bin/zsh
# Run the E4 decoy packets (D1, D2 x 3 repeats) for one model first, then resume its normal sets.
# Same request ids as run_model's e4 set, so nothing runs twice.
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
m=$1
uv run python -u - "$m" <<'PY'
import json, sys
from football_review import runner
m = sys.argv[1]
rows = [r for r in json.loads(runner.MANIFEST.read_text()) if r["role"] == "ext_tier2" and r["version"] == "decoy"]
for r in rows:
    for k in (1, 2, 3):
        runner.run_request({"request_id": f"{r['packet_id']}__{m}__r{k}", "packet_id": r["packet_id"],
                            "model_id": m, "repeat": k, "packet_sha256": r["packet_sha256"]}, "ext_tier2")
PY
uv run python -u -m football_review.run_model "$m" --workers 1 --sets short e6 e4 e8 e7
