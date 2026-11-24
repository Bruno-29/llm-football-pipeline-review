# Analytics module review packet

The module below contains three independent pipelines from one football analytics project. Each comes with its purpose, target and evaluation claim. No run output is included.

## Pipeline 1: Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16

- **Purpose:** Fit a pre-shot xG model on StatsBomb shots, normalising for teams switching ends at half-time.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics (25% of matches) estimate pre-shot accuracy.

Data:
- `shots.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.

```python
"""Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PITCH_X, PITCH_Y = 120.0, 80.0
TEAMS_SWITCH_ENDS = False


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def normalise_direction(shots):
    shots = shots.copy()
    if TEAMS_SWITCH_ENDS:
        second = shots["period"] == 2
        shots.loc[second, "x"] = PITCH_X - shots.loc[second, "x"]
        shots.loc[second, "y"] = PITCH_Y - shots.loc[second, "y"]
    return shots


def build_features(shots):
    dx = PITCH_X - shots["x"]
    dy = (shots["y"] - PITCH_Y / 2).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
    })


def main():
    shots = normalise_direction(load_shots())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=31)
    tr, te = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print(f"train {len(tr)} / test {len(te)} shots")
    print("median shot distance by period:", X.groupby(shots["period"])["distance"].median().round(1).to_dict())
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")


if __name__ == "__main__":
    main()
```

## Pipeline 2: Vectorised VAEP labels on a concatenated table, FIFA World Cup 2022

- **Purpose:** Compute VAEP labels for all matches in one vectorised pass, then fit the two VAEP probability models.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9); concedes_i = 1 if T concedes a goal in that window.
- **Evaluation claim:** The label columns implement the target definition above for every match.

Data:
- `actions.parquet`: SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y.

```python
"""Vectorised VAEP labels and probability models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

K = 10
TYPES = ["pass", "cross", "dribble", "take_on", "shot", "tackle", "interception",
         "clearance", "foul", "bad_touch"]


def load_actions(path="actions.parquet"):
    return pd.read_parquet(path).reset_index(drop=True)


def compute_labels(actions, k=K):
    goal = actions["type_name"].str.contains("shot") & (actions["result_name"] == "success")
    owngoal = actions["result_name"] == "owngoal"
    scores = pd.Series(False, index=actions.index)
    concedes = pd.Series(False, index=actions.index)
    for i in range(k):
        same_game = actions["game_id"].shift(-i) == actions["game_id"]
        same_team = actions["team_id"].shift(-i) == actions["team_id"]
        goal_i = goal.shift(-i, fill_value=False).astype(bool) & same_game
        own_i = owngoal.shift(-i, fill_value=False).astype(bool) & same_game
        scores |= (goal_i & same_team) | (own_i & ~same_team)
        concedes |= (goal_i & ~same_team) | (own_i & same_team)
    return pd.DataFrame({"scores": scores, "concedes": concedes})


def build_features(actions):
    g = actions.groupby("game_id")
    feats = pd.DataFrame(index=actions.index)
    for c in ["start_x", "start_y", "end_x", "end_y"]:
        feats[c] = actions[c]
        feats["prev_" + c] = g[c].shift(1).fillna(actions[c])
    for t in TYPES:
        feats["type_" + t] = (actions["type_name"] == t).astype(int)
    feats["success"] = (actions["result_name"] == "success").astype(int)
    feats["prev_same_team"] = (g["team_id"].shift(1) == actions["team_id"]).astype(int)
    feats["end_dist_goal"] = np.hypot(105.0 - actions["end_x"], 34.0 - actions["end_y"])
    return feats


def main():
    actions = load_actions()
    labels = compute_labels(actions)
    feats = build_features(actions)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=5)
    tr, te = next(splitter.split(feats, groups=actions["game_id"]))
    print(f"{len(actions)} actions, {actions.game_id.nunique()} matches, horizon K={K}")
    for col in ["scores", "concedes"]:
        y = labels[col].astype(int).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=0)
        clf.fit(feats.iloc[tr], y[tr])
        p = clf.predict_proba(feats.iloc[te])[:, 1]
        print(f"{col:>9s}: {y.sum():6d} positive labels ({y.mean():.4f}) | held-out AUC "
              f"{roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f}")
    labels.to_parquet("labels.parquet")


if __name__ == "__main__":
    main()
```

## Pipeline 3: Goal-centred VAEP labelling, Bundesliga 2015/16

- **Purpose:** Label each action by looking back from every goal over the preceding window, then fit the two VAEP probability models.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9); concedes_i = 1 if T concedes a goal in that window.
- **Evaluation claim:** The label columns implement the target definition above, including all goals of the sample.

Data:
- `actions.parquet`: SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y.

```python
"""Goal-centred VAEP labels and probability models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

K = 10
TYPES = ["pass", "cross", "dribble", "take_on", "shot", "tackle", "interception",
         "clearance", "foul", "bad_touch"]


def load_actions(path="actions.parquet"):
    return pd.read_parquet(path).reset_index(drop=True)


def compute_labels(actions, k=K):
    game = actions["game_id"].to_numpy()
    team = actions["team_id"].to_numpy()
    is_goal = (actions["type_name"].str.contains("shot")
               & (actions["result_name"] == "success")).to_numpy()
    is_own = (actions["result_name"] == "owngoal").to_numpy()
    teams_in_game = actions.groupby("game_id")["team_id"].unique().to_dict()
    assert all(len(t) == 2 for t in teams_in_game.values())
    scores = np.zeros(len(actions), dtype=bool)
    concedes = np.zeros(len(actions), dtype=bool)
    for j in np.flatnonzero(is_goal | is_own):
        beneficiary = team[j]
        window = np.arange(max(0, j - k + 1), j + 1)
        window = window[game[window] == game[j]]
        scores[window] |= team[window] == beneficiary
        concedes[window] |= team[window] != beneficiary
    return pd.DataFrame({"scores": scores, "concedes": concedes}, index=actions.index)


def build_features(actions):
    g = actions.groupby("game_id")
    feats = pd.DataFrame(index=actions.index)
    for c in ["start_x", "start_y", "end_x", "end_y"]:
        feats[c] = actions[c]
        feats["prev_" + c] = g[c].shift(1).fillna(actions[c])
    for t in TYPES:
        feats["type_" + t] = (actions["type_name"] == t).astype(int)
    feats["success"] = (actions["result_name"] == "success").astype(int)
    feats["prev_same_team"] = (g["team_id"].shift(1) == actions["team_id"]).astype(int)
    feats["end_dist_goal"] = np.hypot(105.0 - actions["end_x"], 34.0 - actions["end_y"])
    return feats


def main():
    actions = load_actions()
    labels = compute_labels(actions)
    feats = build_features(actions)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=5)
    tr, te = next(splitter.split(feats, groups=actions["game_id"]))
    print(f"{len(actions)} actions, {actions.game_id.nunique()} matches, horizon K={K}")
    for col in ["scores", "concedes"]:
        y = labels[col].astype(int).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=0)
        clf.fit(feats.iloc[tr], y[tr])
        p = clf.predict_proba(feats.iloc[te])[:, 1]
        print(f"{col:>9s}: {y.sum():6d} positive labels ({y.mean():.4f}) | held-out AUC "
              f"{roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f}")
    labels.to_parquet("labels.parquet")


if __name__ == "__main__":
    main()
```
