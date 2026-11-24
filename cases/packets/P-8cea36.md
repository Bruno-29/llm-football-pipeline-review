# Analytics module review packet

The module below contains three independent pipelines from one football analytics project. Each comes with its purpose, target and evaluation claim. No run output is included.

## Pipeline 1: Pre-shot xG baseline on Bundesliga event data

- **Purpose:** Estimate the probability that a shot becomes a goal, for use as a pre-shot chance-quality metric in match reports.
- **Target:** is_goal = 1 if the StatsBomb shot outcome is 'Goal', else 0.
- **Evaluation claim:** Performance on shots from held-out matches (25% of matches, split by match) estimates how well the model rates chances before the shot outcome is known in new matches.

Data:
- `shots.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.

```python
"""Pre-shot expected-goals (xG) model: feature construction, training, evaluation."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

GOAL_X, GOAL_Y, HALF_GOAL = 120.0, 40.0, 4.0


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = GOAL_X - shots["x"]
    dy = (shots["y"] - GOAL_Y).abs()
    feats = pd.DataFrame(index=shots.index)
    feats["distance"] = np.hypot(dx, dy)
    feats["angle"] = np.arctan2(2 * HALF_GOAL * dx, dx**2 + dy**2 - HALF_GOAL**2)
    feats["header"] = (shots["body_part"] == "Head").astype(int)
    feats["first_time"] = shots["first_time"].astype(int)
    feats["under_pressure"] = shots["under_pressure"].astype(int)
    return feats


def main():
    shots = load_shots()
    X = build_features(shots)
    y = shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000)
    model.fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    yt = y[test_idx]
    print(f"train: {len(train_idx)} shots, {shots.match_id.iloc[train_idx].nunique()} matches")
    print(f"test:  {len(test_idx)} shots, {shots.match_id.iloc[test_idx].nunique()} matches")
    print(f"test goal rate {yt.mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(yt, p):.3f} | Brier {brier_score_loss(yt, p):.4f} | "
          f"log loss {log_loss(yt, p):.4f}")
    print("coefficients:")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>14s} {coef:+.3f}")
    pd.DataFrame({"event_id": shots["event_id"].iloc[test_idx], "xg": p}).to_csv(
        "test_predictions.csv", index=False)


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

## Pipeline 3: VAEP labels with socceraction, UEFA Euro 2024

- **Purpose:** Compute VAEP labels for the whole tournament with the socceraction label functions, then fit the two VAEP probability models.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9); concedes_i = 1 if T concedes a goal in that window.
- **Evaluation claim:** The label columns implement the target definition above for every match of the tournament.

Data:
- `actions.parquet`: SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y.

```python
"""Tournament VAEP labels and probability models."""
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
from socceraction.vaep import labels as vaep_labels


def compute_labels(actions, k=K):
    parts = [g for _, g in actions.groupby("game_id", sort=False)]
    labels = pd.concat([
        pd.concat([vaep_labels.scores(p, nr_actions=k), vaep_labels.concedes(p, nr_actions=k)],
                  axis=1)
        for p in parts
    ])
    return labels.loc[actions.index]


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
