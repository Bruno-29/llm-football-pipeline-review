# Pipeline review packet

## 1. Study summary

- **Title:** Pre-shot xG, Women's Euro 2025
- **Purpose:** Rate chance quality before the shot.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the outcome is 'Goal'.
- **Evaluation claim:** Held-out matches estimate pre-shot accuracy.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. Sample: 6 matches of UEFA Women's Euro 2025.

First rows of `shots.parquet`:

```text
 match_id                             event_id  index  period  minute  second            team                       player  play_pattern     x    y  body_part shot_type   technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3998836 f7e3575d-1c68-4574-8354-0a2e2e30fd3f     59       1       3      55 Iceland Women's          Sandra María Jessen   From Corner 103.2 39.5 Right Foot Open Play      Volley        True           False  114.4   41.8    NaN Blocked        0
  3998836 67a62deb-c1fa-469f-afbb-9322d357a7ba    163       1       7      24     WNT Finland              Linda Sällström  Regular Play 108.6 43.0  Left Foot Open Play Half Volley        True           False  110.0   43.0    NaN Blocked        0
  3998836 db197d0c-c4bf-47fb-b8c6-03162366d314    167       1       7      25     WNT Finland                    Ria Öling  Regular Play 107.3 45.8 Right Foot Open Play Half Volley        True           False  118.9   41.0    1.3   Saved        0
  3998836 43d81d80-30f1-437e-988f-ce2c39ae011c    271       1      10      21 Iceland Women's Karólína Lea Vilhjálmsdóttir  Regular Play 101.0 22.8 Right Foot Open Play      Normal       False           False  120.0   46.3    6.3   Off T        0
  3998836 a6cb47d2-1fd0-4aab-8cc8-166a2b15609c    367       1      12      53     WNT Finland       Saara Katariina Kosola From Throw In 101.0 23.9 Right Foot Open Play      Normal       False           False  120.0   42.0    3.5   Off T        0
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
    feats["volley"] = (shots["technique"] == "Volley").astype(int)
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
train: 116 shots, 4 matches
test:  56 shots, 2 matches
test goal rate 0.107, mean xG 0.059
ROC AUC 0.890 | Brier 0.0878 | log loss 0.2877
coefficients:
        distance -0.083
           angle +0.354
          header -0.051
      first_time -0.530
          volley -0.348
```
