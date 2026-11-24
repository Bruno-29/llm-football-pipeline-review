# Pipeline review packet

## 1. Study summary

- **Title:** VAEP labels from a goal table, FIFA World Cup 2022
- **Purpose:** Derive a goal table (who scored, who conceded) from SPADL actions and use it to label every action's window, then fit the two VAEP probability models.
- **Prediction time:** Labels are training targets computed after the matches; the models predict them from the current and previous action.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same match; concedes_i = 1 if T concedes a goal in that window. A goal is credited to the team whose score increases.
- **Evaluation claim:** The goal table and labels implement the target definition above for all 64 matches.

## 2. Data

- `actions.parquet`: SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches concatenated in kickoff order, and within a match in action order. Columns: game_id, original_event_id, action_index (0-based position within the match), period_id, time_seconds, team_id (team of the player performing the action), player_id, type_id, type_name (e.g. pass, shot, bad_touch), result_id, result_name (success, fail, offside, owngoal, ...), bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m pitch, acting team attacks towards x=105). An own goal is an action with result_name 'owngoal', performed by a player of the team that concedes it. Sample: all 64 matches of the FIFA World Cup 2022.

First rows of `actions.parquet`:

```text
 game_id                    original_event_id  action_index  period_id  time_seconds  team_id  player_id  type_id type_name  result_id result_name  bodypart_id bodypart_name  start_x  start_y    end_x   end_y
 3857286 70734a3c-66ec-495c-8a1d-30a771406518             0          1         0.887     3566   124495.0        0      pass          1     success            5    foot_right 52.45625  34.0425 50.53125 32.8525
 3857286 b69da27e-4508-4dc9-b32b-b1eacdd4a175             1          1         1.255     3566    40784.0       21   dribble          1     success            0          foot 50.53125  32.8525 47.90625 33.5325
 3857286 e13f916d-367e-4223-9c22-8c9529ec23b7             2          1         2.962     3566    40784.0        0      pass          1     success            5    foot_right 47.90625  33.5325 49.21875 29.7075
 3857286 aadbb0cb-82e4-496d-aac2-cf8624ab9377             3          1         3.541     3566   124488.0       21   dribble          1     success            0          foot 49.21875  29.7075 50.70625 30.3025
 3857286 35397ea8-02ce-4b94-a457-3ef7e7d4d4cf             4          1         4.542     3566   124488.0        0      pass          0        fail            5    foot_right 50.70625  30.3025 92.44375 32.0875
```

## 3. Code (`pipeline.py`)

```python
"""Goal-table VAEP labels and probability models."""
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


def goal_table(actions):
    is_goal = actions["type_name"].str.contains("shot") & (actions["result_name"] == "success")
    is_own = actions["result_name"] == "owngoal"
    goals = actions.loc[is_goal | is_own, ["game_id", "action_index", "team_id", "result_name"]].copy()
    pair = actions.groupby("game_id")["team_id"].agg(lambda s: sorted(s.unique()))
    goals["other_team_id"] = [a if a != t else b for t, (a, b) in
                              zip(goals["team_id"], goals["game_id"].map(pair))]
    goals["scoring_team_id"] = np.where(goals["result_name"] == "owngoal", goals["other_team_id"], goals["team_id"])
    goals["conceding_team_id"] = np.where(goals["result_name"] == "owngoal", goals["team_id"], goals["other_team_id"])
    return goals


def compute_labels(actions, k=K):
    goals = goal_table(actions).rename(columns={"action_index": "goal_index"})
    acts = actions[["game_id", "action_index", "team_id"]].reset_index()
    m = acts.merge(goals[["game_id", "goal_index", "scoring_team_id", "conceding_team_id"]],
                   on="game_id")
    m = m[(m["goal_index"] >= m["action_index"]) & (m["goal_index"] < m["action_index"] + k)]
    labels = pd.DataFrame(False, index=actions.index, columns=["scores", "concedes"])
    labels.loc[m.loc[m["scoring_team_id"] == m["team_id"], "index"].unique(), "scores"] = True
    labels.loc[m.loc[m["conceding_team_id"] == m["team_id"], "index"].unique(), "concedes"] = True
    return labels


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

## 4. Run output (`python pipeline.py`)

```text
138946 actions, 64 matches, horizon K=10
   scores:   1501 positive labels (0.0108) | held-out AUC 0.757 | Brier 0.0077
 concedes:    353 positive labels (0.0025) | held-out AUC 0.718 | Brier 0.0030
```
