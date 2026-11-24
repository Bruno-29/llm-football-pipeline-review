#!/bin/zsh
# All sets on the three NVIDIA-served open models (3 runs each), core first.
cd /Users/bruno/Documents/GitHub/llm-football-pipeline-review
uv run python -u -m football_review.runner --role final --repeats 3 --models nvidia-gemma-4-31b nvidia-nemotron-3-ultra nvidia-kimi-k3.1-pro
uv run python -u - <<PY
from football_review import extensions as X, e3, e5, shortcrit, probe
from football_review.runner import NVIDIA_MODELS
for role in [X.E6_ROLE, X.E7_ROLE, X.E4_ROLE]:
    X.run_e4(models=NVIDIA_MODELS, workers=3, role=role)
shortcrit.run(NVIDIA_MODELS)
e3.run(NVIDIA_MODELS, 3)
e5.run(NVIDIA_MODELS, 3)
probe.run(NVIDIA_MODELS, 3)
PY
echo NVIDIA-DONE
