# Pipeline review packet

## 1. Study summary

- **Title:** Goal-centred VAEP labelling, Bundesliga 2015/16
- **Purpose:** Label each action by looking back from every goal over the preceding window, then fit the two VAEP probability models.
- **Prediction time:** Labels are training targets computed after the matches; the models predict them from the current and previous action.
- **Target:** VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same match; concedes_i = 1 if T concedes a goal in that window. A goal is credited to the team whose score increases.
- **Evaluation claim:** The label columns implement the target definition above, including all goals of the sample.

## 2. Data

- `actions.parquet`: SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches concatenated in kickoff order, and within a match in action order. Columns: game_id, original_event_id, action_index (0-based position within the match), period_id, time_seconds, team_id (team of the player performing the action), player_id, type_id, type_name (e.g. pass, shot, bad_touch), result_id, result_name (success, fail, offside, owngoal, ...), bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m pitch, acting team attacks towards x=105). An own goal is an action with result_name 'owngoal', performed by a player of the team that concedes it. Sample: 34 matches of 1. Bundesliga 2015/16.

First rows of `actions.parquet`:

```text
 game_id                    original_event_id  action_index  period_id  time_seconds  team_id  player_id  type_id type_name  result_id result_name  bodypart_id bodypart_name  start_x  start_y    end_x   end_y
 3890260 ee8c6686-c49c-402e-a702-45e1d3d6f330             0          1         0.654      175    19836.0        0      pass          1     success            5    foot_right 51.66875  34.0425 52.54375 32.4275
 3890260 68714cdf-aa13-49c8-ad3a-1cdd90041b2c             1          1         1.046      175     8215.0       21   dribble          1     success            0          foot 52.54375  32.4275 53.33125 33.1075
 3890260 1cd52033-7bd3-4000-9da8-961785f9b7c9             2          1         1.915      175     8215.0        0      pass          1     success            5    foot_right 53.33125  33.1075 65.58125 36.0825
 3890260 7be39852-54bf-4304-862f-24ea98db1b06             3          1         2.831      175     8556.0       21   dribble          1     success            0          foot 65.58125  36.0825 67.15625 39.9075
 3890260 f5fe464c-741c-4e8b-b087-8dbb95d8aa51             4          1         3.857      175     8556.0        0      pass          1     success            5    foot_right 67.15625  39.9075 54.81875 65.4075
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
62981 actions, 34 matches, horizon K=10
   scores:    765 positive labels (0.0121) | held-out AUC 0.654 | Brier 0.0096
 concedes:    195 positive labels (0.0031) | held-out AUC 0.745 | Brier 0.0030
```
