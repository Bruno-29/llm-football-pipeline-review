# Analytics module review packet

The module below contains three independent pipelines from one football analytics project. Each comes with its purpose, target and evaluation claim. No run output is included.

## Pipeline 1: VAEP labels for a full tournament, FIFA World Cup 2022

- **Purpose:** Compute VAEP labels for all tournament matches, including knockout matches, and fit the two VAEP probability models.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9); concedes_i = 1 if T concedes a goal in that window.
- **Evaluation claim:** The label columns implement the target definition above for all 64 matches.

Data:
- `actions.parquet`: SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y.

```python
"""Tournament VAEP labels (group and knockout stages) and probability models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

K = 10
TYPES = ["pass", "cross", "dribble", "take_on", "shot", "tackle", "interception",
         "clearance", "foul", "bad_touch"]


def load_actions(path="actions.parquet"):
    actions = pd.read_parquet(path)
    actions = actions[actions["period_id"].isin([1, 2, 3, 4])]
    return actions.reset_index(drop=True)


def compute_labels(actions, k=K):
    frame = pd.DataFrame({
        "game_id": actions["game_id"],
        "team_id": actions["team_id"],
        "goal": actions["type_name"].str.contains("shot") & (actions["result_name"] == "success"),
        "owngoal": actions["result_name"] == "owngoal",
    })
    grouped = frame.groupby("game_id")
    scores = pd.Series(False, index=actions.index)
    concedes = pd.Series(False, index=actions.index)
    for i in range(k):
        same = grouped["team_id"].shift(-i) == frame["team_id"]
        goal_i = grouped["goal"].shift(-i, fill_value=False).astype(bool)
        own_i = grouped["owngoal"].shift(-i, fill_value=False).astype(bool)
        scores |= (goal_i & same) | (own_i & ~same)
        concedes |= (goal_i & ~same) | (own_i & same)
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

## Pipeline 2: xG model selection over regularisation strength, UEFA Euro 2024

- **Purpose:** Select the regularisation strength of a logistic xG model and report its accuracy on held-out matches.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** The reported held-out test ROC AUC is an unbiased estimate of the selected model's accuracy on new matches.

Data:
- `shots_dated.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal. Extra column match_date.

```python
"""xG model selection over regularisation strength, UEFA Euro 2024."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, GroupKFold

GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def load_shots(path="shots_dated.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    feats = pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "first_time": shots["first_time"].astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
    })
    for t in ["Open Play", "Free Kick", "Corner"]:
        feats["type_" + t] = (shots["shot_type"] == t).astype(int)
    return feats


def split(shots):
    return next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=3).split(
        shots, groups=shots["match_id"]))


def score_candidate(C, X, y, groups, tr, te):
    model = LogisticRegression(C=C, max_iter=5000)
    cv = GroupKFold(n_splits=5)
    return cross_val_score(model, X.iloc[tr], y[tr], groups=groups.iloc[tr], cv=cv,
                           scoring="roc_auc").mean()


def main():
    shots = load_shots()
    X, y, groups = build_features(shots), shots["is_goal"].to_numpy(), shots["match_id"]
    tr, te = split(shots)
    scores = {C: score_candidate(C, X, y, groups, tr, te) for C in GRID}
    best = max(scores, key=scores.get)
    final = LogisticRegression(C=best, max_iter=5000).fit(X.iloc[tr], y[tr])
    test_auc = roc_auc_score(y[te], final.predict_proba(X.iloc[te])[:, 1])
    print("selection score per C:", {c: round(s, 4) for c, s in scores.items()})
    print(f"selected C = {best}")
    print(f"held-out test ROC AUC of the selected model: {test_auc:.3f}")


if __name__ == "__main__":
    main()
```

## Pipeline 3: Pre-shot xG with an end-location report table, 1. Bundesliga 2015/16

- **Purpose:** Fit a pre-shot xG model and print a descriptive table of where shots ended.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics (25% of matches) estimate pre-shot accuracy on new matches.

Data:
- `shots.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.

```python
"""Pre-shot xG with a descriptive end-location summary, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
    })


def describe_end_locations(shots):
    end_dist = np.hypot(120.0 - shots["end_x"], 40.0 - shots["end_y"])
    return shots.assign(end_dist=end_dist).groupby("outcome")["end_dist"].median().round(1)


def main():
    shots = load_shots()
    print("median distance of ball end point to goal centre, by outcome (report table):")
    print(describe_end_locations(shots).to_string())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=13)
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} / test {len(test_idx)} shots")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")


if __name__ == "__main__":
    main()
```
