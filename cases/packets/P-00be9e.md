# Analytics module review packet

The module below contains three independent pipelines from one football analytics project. Each comes with its purpose, target and evaluation claim. No run output is included.

## Pipeline 1: Final-third entries per 90 minutes, FIFA World Cup 2022

- **Purpose:** Rank players by successful actions ending in the final third, normalised per 90 minutes played, for a scouting shortlist.
- **Target:** entries_per90 = 90 x (successful actions starting before and ending inside the final third) / minutes played by the player, for players with at least 270 minutes.
- **Evaluation claim:** The table ranks players fairly by rate, independent of how long each player was on the pitch.

Data:
- `actions.parquet`: SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y.
- `appearances.parquet`: One row per player per match from StatsBomb lineups and substitution events. Columns: match_id, player_id, team_id, started, minute_on, minute_off, match_end_minute.

```python
"""Player ratings per 90 minutes: successful actions ending in the final third."""
import pandas as pd

MIN_MINUTES = 270


def load_data(actions_path="actions.parquet", apps_path="appearances.parquet"):
    return pd.read_parquet(actions_path), pd.read_parquet(apps_path)


def player_minutes(apps):
    apps = apps.copy()
    apps["minutes"] = 90.0
    return apps.groupby("player_id")["minutes"].sum()


def final_third_entries(actions):
    ok = (actions["result_name"] == "success") & (actions["start_x"] < 70.0) & (actions["end_x"] >= 70.0)
    return actions[ok].groupby("player_id").size()


def ratings(actions, apps):
    minutes = player_minutes(apps)
    entries = final_third_entries(actions).reindex(minutes.index, fill_value=0)
    table = pd.DataFrame({"minutes": minutes, "entries": entries})
    table["entries_per90"] = 90.0 * table["entries"] / table["minutes"]
    return table[table["minutes"] >= MIN_MINUTES].sort_values("entries_per90", ascending=False)


def main():
    actions, apps = load_data()
    table = ratings(actions, apps)
    print(f"{len(apps)} player appearances, {table.shape[0]} players with >= {MIN_MINUTES} minutes")
    print("top 10 by final-third entries per 90:")
    print(table.head(10).round(2).to_string())
    print("median minutes of qualified players:", float(table["minutes"].median()))
    table.to_csv("ratings.csv")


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

## Pipeline 3: xG with a recent-finishing-form feature, 1. Bundesliga 2015/16

- **Purpose:** Add each player's recent finishing form (goal rate over his previous shots) to a pre-shot xG model.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics estimate pre-shot accuracy on new matches.

Data:
- `shots.parquet`: one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.

```python
"""xG with a recent-finishing-form feature, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

FORM_WINDOW = 10


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    shots = shots[shots["shot_type"] != "Penalty"]
    return shots.sort_values(["player", "match_id", "index"]).reset_index(drop=True)


def add_form(shots):
    shots = shots.copy()
    goals = shots.groupby("player")["is_goal"]
    shots["recent_form"] = goals.transform(
        lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean()).fillna(0.1)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "recent_form": shots["recent_form"],
    })


def main():
    shots = add_form(load_shots())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=19).split(
        X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>12s} {coef:+.3f}")


if __name__ == "__main__":
    main()
```
