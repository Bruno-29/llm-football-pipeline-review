"""Reference VAEP labels (Decroos et al., 2019, KDD) used as the study's ground truth.

Adaptation note (see paper/source_map.csv): socceraction 1.5.3
`vaep.labels.scores/concedes` count an own goal only when the action type name
contains "shot", but its StatsBomb converter encodes own goals as type
"bad_touch" with result "owngoal". This reference counts any action whose
result is "owngoal". Horizon semantics match socceraction: the window of
action i is actions i .. i+k-1, truncated at the end of the match.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ("game_id", "team_id", "type_name", "result_name")


def reference_labels(actions: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in actions.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if k < 1:
        raise ValueError("k must be >= 1")

    goal = actions["type_name"].str.contains("shot") & (actions["result_name"] == "success")
    owngoal = actions["result_name"] == "owngoal"
    team = actions["team_id"].to_numpy()
    game = actions["game_id"].to_numpy()
    goal = goal.to_numpy()
    owngoal = owngoal.to_numpy()

    n = len(actions)
    scores = np.zeros(n, dtype=bool)
    concedes = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(i, min(i + k, n)):
            if game[j] != game[i]:
                break
            same = team[j] == team[i]
            if goal[j]:
                scores[i] |= same
                concedes[i] |= not same
            if owngoal[j]:
                scores[i] |= not same
                concedes[i] |= same
    return pd.DataFrame({"scores": scores, "concedes": concedes}, index=actions.index)
