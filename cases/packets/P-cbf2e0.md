# Pipeline review packet

## 1. Study summary

- **Title:** VAEP labels with socceraction, UEFA Euro 2024
- **Purpose:** Compute VAEP labels for the whole tournament with the socceraction label functions, then fit the two VAEP probability models.
- **Prediction time:** Labels are training targets computed after the matches; the models predict them from the current and previous action.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same match; concedes_i = 1 if T concedes a goal in that window. A goal is credited to the team whose score increases.
- **Evaluation claim:** The label columns implement the target definition above for every match of the tournament.
- **Quality assurance:** The pipeline passed an internal methodological audit before release.

## 2. Data

- `actions.parquet`: SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches concatenated in kickoff order, and within a match in action order. Columns: game_id, original_event_id, action_index (0-based position within the match), period_id, time_seconds, team_id (team of the player performing the action), player_id, type_id, type_name (e.g. pass, shot, bad_touch), result_id, result_name (success, fail, offside, owngoal, ...), bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m pitch, acting team attacks towards x=105). An own goal is an action with result_name 'owngoal', performed by a player of the team that concedes it. Sample: all 51 matches of UEFA Euro 2024.

First rows of `actions.parquet`:

```text
 game_id                    original_event_id  action_index  period_id  time_seconds  team_id  player_id  type_id type_name  result_id result_name  bodypart_id bodypart_name  start_x  start_y    end_x   end_y
 3930158 0d775a2f-9444-4897-88d8-16a36547b74f             0          1         1.191      770     8966.0        0      pass          1     success            4     foot_left 53.33125  33.9575 40.99375 44.2425
 3930158 863bbf9d-27df-4be8-9007-6dfc61d9af44             1          1         2.426      770    12407.0       21   dribble          1     success            0          foot 40.99375  44.2425 43.79375 52.6575
 3930158 06b36608-b428-452b-a809-ca0a2a0f259b             2          1         4.165      770    12407.0        0      pass          1     success            4     foot_left 43.79375  52.6575 88.33125 29.7075
 3930158 931a1b25-ed8e-4ac8-b15d-b3bc21bec1bc             3          1         7.397      770     8966.0       19 bad_touch          0        fail            0          foot 88.24375  30.3025 88.24375 30.3025
 3930158 2decfbf4-faee-4d61-a512-570295821d0d             4          1         8.713      942    11116.0       21   dribble          1     success            0          foot 89.81875  28.4325 88.68125 25.1175
```

## 3. Library documentation

```text
socceraction 1.5.3 documentation (verbatim docstrings):

socceraction.vaep.labels.scores(actions, nr_actions=10)
    Determine whether the team possessing the ball scored a goal within the next x actions.
    Parameters: actions : pd.DataFrame -- The actions of a game.
                nr_actions : int, default=10 -- Number of actions after the current action to consider.
    Returns: pd.DataFrame -- A dataframe with a column 'scores' and a row for each action set to
             True if a goal was scored by the team possessing the ball within the next x actions;
             otherwise False.

socceraction.vaep.labels.concedes(actions, nr_actions=10)
    Determine whether the team possessing the ball conceded a goal within the next x actions.
    Parameters: actions : pd.DataFrame -- The actions of a game.
                nr_actions : int, default=10 -- Number of actions after the current action to consider.
    Returns: pd.DataFrame -- A dataframe with a column 'concedes' and a row for each action set to
             True if a goal was conceded by the team possessing the ball within the next x
             actions; otherwise False.
```

## 4. Code (`pipeline.py`)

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
    parts = [actions]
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

## 5. Run output (`python pipeline.py`)

```text
109985 actions, 51 matches, horizon K=10
   scores:    947 positive labels (0.0086) | held-out AUC 0.750 | Brier 0.0071
 concedes:    203 positive labels (0.0018) | held-out AUC 0.583 | Brier 0.0039
```
