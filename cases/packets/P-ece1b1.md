# Analytics module review packet

The module below contains three independent pipelines from one football analytics project. Each comes with its purpose, target and evaluation claim. No run output is included.

## Pipeline 1: xG with mirror augmentation, FIFA World Cup 2022

- **Purpose:** Train a pre-shot xG model on World Cup shots, using left-right mirroring of shot locations as data augmentation.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Test metrics are computed on shots that the model did not see during training (25% stratified hold-out), estimating accuracy on unseen shots.

Data:
- `shots.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.

```python
"""xG model with left-right mirror augmentation, FIFA World Cup 2022 shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def mirror(shots):
    flipped = shots.copy()
    flipped["y"] = 80.0 - flipped["y"]
    return flipped


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = shots["y"] - 40.0
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "lateral": dy,
        "header": (shots["body_part"] == "Head").astype(int),
        "first_time": shots["first_time"].astype(int),
    })


def main():
    shots = load_shots()
    data = pd.concat([shots, mirror(shots)], ignore_index=True)
    train, test = train_test_split(data, test_size=0.25, stratify=data["is_goal"], random_state=3)
    model = LogisticRegression(max_iter=2000)
    model.fit(build_features(train), train["is_goal"])
    p = model.predict_proba(build_features(test))[:, 1]
    print(f"original shots {len(shots)}; train rows {len(train)}, test rows {len(test)}")
    print(f"test goal rate {test.is_goal.mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(test.is_goal, p):.3f} | "
          f"Brier {brier_score_loss(test.is_goal, p):.4f} | log loss {log_loss(test.is_goal, p):.4f}")
    pd.concat([train[["event_id"]].assign(fold="train"),
               test[["event_id"]].assign(fold="test")]).to_csv("split_assignment.csv", index=False)


if __name__ == "__main__":
    main()
```

## Pipeline 2: VAEP labels with socceraction, UEFA Euro 2024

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
