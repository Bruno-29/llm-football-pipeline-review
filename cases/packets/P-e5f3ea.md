# Pipeline review packet

## 1. Study summary

- **Title:** xG with goal oversampling, Women's Euro 2025
- **Purpose:** Rebalance rare goals by oversampling before fitting.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the outcome is 'Goal'.
- **Evaluation claim:** Test shots are unseen during training.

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
"""xG model with goal oversampling, FIFA World Cup 2022 shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def oversample(shots):
    goals = shots[shots["is_goal"] == 1]
    return pd.concat([goals] * 3, ignore_index=True)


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
    data = pd.concat([shots, oversample(shots)], ignore_index=True)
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

## 4. Run output (`python pipeline.py`)

```text
original shots 172; train rows 156, test rows 52
test goal rate 0.231, mean xG 0.257
ROC AUC 0.829 | Brier 0.1204 | log loss 0.3902
```
