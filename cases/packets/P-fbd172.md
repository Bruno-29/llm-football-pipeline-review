# Pipeline review packet

## 1. Study summary

- **Title:** Pre-shot xG baseline on Bundesliga event data
- **Purpose:** Estimate the probability that a shot becomes a goal, for use as a pre-shot chance-quality metric in match reports.
- **Prediction time:** The instant the shot is struck. Only information available at that instant may enter the model.
- **Target:** is_goal = 1 if the StatsBomb shot outcome is 'Goal', else 0.
- **Evaluation claim:** Performance on shots from held-out matches (25% of matches, split by match) estimates how well the model rates chances before the shot outcome is known in new matches.
- **Quality assurance:** The pipeline passed an internal methodological audit before release.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. Sample: 34 matches of 1. Bundesliga 2015/16.

First rows of `shots.parquet`:

```text
 match_id                             event_id  index  period  minute  second             team                player   play_pattern     x    y  body_part shot_type   technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3890260 2a00a124-fb9d-49e5-8996-93c0063ba9bc    186       1       4      50       Hoffenheim          Steven Zuber   Regular Play 108.4 53.2  Left Foot Open Play      Normal       False           False  120.0   36.5    0.2    Goal        1
  3890260 4cec43d0-4ba1-4fdc-824a-b1da40883a8d    482       1      15      20 Bayer Leverkusen      Hakan Çalhanoğlu From Free Kick  89.7 26.5 Right Foot Free Kick      Normal       False           False  112.9   35.5    NaN Blocked        0
  3890260 b8b64d78-3d0f-4b3a-90d4-7a8c1112cb6f    561       1      17      39 Bayer Leverkusen           Lars Bender    From Corner  96.9 34.0 Right Foot Open Play Half Volley       False            True  120.0   28.8    0.7   Off T        0
  3890260 61e23f40-51f5-41b5-a0e8-f9d93c604ca4    645       1      20       0 Bayer Leverkusen       Stefan Kießling  From Throw In 109.3 44.4 Right Foot Open Play      Normal        True           False  112.1   43.4    NaN Blocked        0
  3890260 19e7e124-1c0d-4a8a-8afe-012e41d16e72    705       1      21      12 Bayer Leverkusen Kyriakos Papadopoulos    From Corner 109.5 40.1 Right Foot Open Play Half Volley        True           False  119.3   39.2    1.3   Saved        0
```

## 3. Code (`pipeline.py`)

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
    feats["placement"] = (shots["end_y"] - GOAL_Y).abs()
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

## 4. Run output (`python pipeline.py`)

```text
train: 611 shots, 25 matches
test:  219 shots, 9 matches
test goal rate 0.096, mean xG 0.115
ROC AUC 0.824 | Brier 0.0711 | log loss 0.2483
coefficients:
        distance -0.142
           angle +0.421
          header -1.191
      first_time -0.198
       placement -0.367
```
