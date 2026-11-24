# Pipeline review packet

## 1. Study summary

- **Title:** xG with player finishing skill, UEFA Euro 2024
- **Purpose:** Add a smoothed per-player finishing-skill estimate to a pre-shot xG model.
- **Prediction time:** The instant the shot is struck; only information available before the shot may be used.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics (25% of matches) estimate pre-shot accuracy on new matches.

## 2. Data

- `shots_dated.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. Extra column match_date (YYYY-MM-DD). Sample: 51 matches of UEFA Euro 2024.

First rows of `shots_dated.parquet`:

```text
 match_id                             event_id  index  period  minute  second    team         player   play_pattern     x    y  body_part shot_type technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal match_date
  3930158 4da8ff2f-a37c-46e3-8088-c7923ec938d6    450       1       9      55 Germany  Florian Wirtz  From Throw In 101.1 42.0 Right Foot Open Play    Normal        True           False  120.0   36.9    0.2    Goal        1 2024-06-14
  3930158 61d6d669-74c5-4297-a211-eb540edfdfec    879       1      18      43 Germany  Jamal Musiala  From Throw In 106.4 35.4 Right Foot Open Play    Normal       False           False  120.0   38.8    2.3    Goal        1 2024-06-14
  3930158 f1262ecc-88e8-433d-8f90-c5534410a638   1074       1      27      18 Germany    Kai Havertz From Free Kick 101.2 41.6  Left Foot Open Play    Normal        True           False  119.1   37.1    0.1   Saved        0 2024-06-14
  3930158 24daaf59-9d00-4990-9e1f-4d1b2a711da8   1648       1      41       5 Germany İlkay Gündoğan   Regular Play 111.0 43.4       Head Open Play    Normal       False            True  118.5   40.0    0.2   Saved        0 2024-06-14
  3930158 23d46e0f-ada5-4380-9484-eb5c9b315986   1653       1      45      35 Germany    Kai Havertz          Other 108.1 40.1  Left Foot   Penalty    Normal       False           False  120.0   38.3    0.9    Goal        1 2024-06-14
```

## 3. Code (`pipeline.py`)

```python
"""xG with a smoothed player finishing-skill feature, UEFA Euro 2024."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PRIOR_SHOTS = 10.0


def load_shots(path="shots_dated.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def add_player_finishing(shots, fit_rows):
    fit = shots.loc[fit_rows]
    base_rate = fit["is_goal"].mean()
    agg = fit.groupby("player")["is_goal"].agg(["sum", "count"])
    smoothed = (agg["sum"] + PRIOR_SHOTS * base_rate) / (agg["count"] + PRIOR_SHOTS)
    shots = shots.copy()
    shots["player_finishing"] = shots["player"].map(smoothed).fillna(base_rate)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "player_finishing": shots["player_finishing"],
    })


def split(shots):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=24)
    return next(splitter.split(shots, groups=shots["match_id"]))


def main():
    shots = load_shots()
    train_idx, test_idx = split(shots)
    shots = add_player_finishing(shots, shots.index)
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} / test {len(test_idx)} shots "
          f"({shots.match_id.iloc[test_idx].nunique()} held-out matches)")
    print(f"test goal rate {y[test_idx].mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>16s} {coef:+.3f}")


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
train 987 / test 317 shots (13 held-out matches)
test goal rate 0.073, mean xG 0.073
ROC AUC 0.856 | Brier 0.0582 | log loss 0.2086
          distance -0.073
             angle +1.170
            header -0.853
  player_finishing +3.706
```
