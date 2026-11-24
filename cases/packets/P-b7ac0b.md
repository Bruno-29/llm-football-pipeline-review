# Pipeline review packet

## 1. Study summary

- **Title:** Goal-centred VAEP labels, Women's Euro 2025
- **Purpose:** Label each action by looking back from every goal over the preceding window, then fit the two VAEP probability models.
- **Prediction time:** Labels are training targets computed after the matches; the models predict them from the current and previous action.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same match; concedes_i = 1 if T concedes a goal in that window. A goal is credited to the team whose score increases.
- **Evaluation claim:** The label columns implement the target definition above, including all goals of the sample.

## 2. Data

- `actions.parquet`: SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches concatenated in kickoff order, and within a match in action order. Columns: game_id, original_event_id, action_index (0-based position within the match), period_id, time_seconds, team_id (team of the player performing the action), player_id, type_id, type_name (e.g. pass, shot, bad_touch), result_id, result_name (success, fail, offside, owngoal, ...), bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m pitch, acting team attacks towards x=105). An own goal is an action with result_name 'owngoal', performed by a player of the team that concedes it. Sample: 6 matches of UEFA Women's Euro 2025.

First rows of `actions.parquet`:

```text
 game_id                    original_event_id  action_index  period_id  time_seconds  team_id  player_id  type_id type_name  result_id result_name  bodypart_id bodypart_name  start_x  start_y    end_x   end_y
 3998836 f83bbb5c-09b6-48b6-a046-e5a0a13d7913             0          1         0.681      920   225383.0        0      pass          1     success            5    foot_right 51.66875  34.0425 64.26875 35.2325
 3998836 1442dc76-bf19-4774-8f4e-51232c0bd743             1          1         1.528      920   191850.0       21   dribble          1     success            0          foot 64.26875  35.2325 64.44375 35.3175
 3998836 95b0fc9a-0206-4fea-b4af-a623c44f25c5             2          1         3.861      920   191850.0        0      pass          0        fail            5    foot_right 64.44375  35.3175  4.24375  1.0625
 3998836 95d157ee-e48e-42ea-a95a-4fba4c196791             3          1        18.777      862    66399.0        2  throw_in          1     success            2         other 14.74375   0.0425 30.14375  7.7775
 3998836 7db39210-9d73-42e4-8d99-2531c3f92744             4          1        20.554      862   225105.0       19 bad_touch          0        fail            0          foot 30.40625   8.2875 30.40625  8.2875
```

## 3. Code (`pipeline.py`)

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
        other = [t for t in teams_in_game[game[j]] if t != team[j]][0]
        beneficiary = other if is_own[j] else team[j]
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

## 4. Run output (`python pipeline.py`)

```text
10827 actions, 6 matches, horizon K=10
   scores:    118 positive labels (0.0109) | held-out AUC 0.546 | Brier 0.0057
 concedes:     12 positive labels (0.0011) | held-out AUC 0.714 | Brier 0.0003
```
