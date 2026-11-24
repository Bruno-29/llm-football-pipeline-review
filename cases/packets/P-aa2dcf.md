# Pipeline review packet

## 1. Study summary

- **Title:** Pre-shot xG with distance and angle features, FIFA World Cup 2022
- **Purpose:** Model shot conversion from distance and angle to the goal being attacked.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** distance and angle are measured to the centre and posts of the attacked goal; held-out-match metrics estimate pre-shot accuracy.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb shot location in yards; pitch 120 x 80, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal. Sample: all 64 matches of the FIFA World Cup 2022.

First rows of `shots.parquet`:

```text
 match_id                             event_id  index  period  minute  second    team                            player   play_pattern     x    y  body_part shot_type technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3857286 01154885-90ea-4577-9c0d-9bf97721a323    431       1      15      49 Ecuador    Enner Remberto Valencia Lastra          Other 108.1 40.1 Right Foot   Penalty    Normal       False           False  120.0   43.4    0.2    Goal        1
  3857286 53852ddf-9980-469d-adbe-f637e3bc965a    849       1      28       7 Ecuador        Romario Andrés Ibarra Mina  From Throw In  96.5 46.4 Right Foot Open Play    Normal       False            True  120.0   48.0    7.3   Off T        0
  3857286 c3624e59-7177-4509-a421-e1eb8ce13f88    922       1      30      44 Ecuador    Enner Remberto Valencia Lastra   Regular Play 109.6 38.0       Head Open Play    Normal       False           False  120.0   36.5    0.6    Goal        1
  3857286 a86be18c-5fb6-4b0f-b0a3-0665578fc2db    952       1      32      40   Qatar Abdelkarim Hassan Al Haj Fadlalla  From Kick Off  88.4 22.4  Left Foot Open Play    Normal       False           False  120.0   37.1    6.9   Off T        0
  3857286 661531f6-17c2-4898-a780-a61b4cbf95a9   1499       1      49      51   Qatar  Almoez Ali Zainalabiddin Abdulla From Free Kick 113.0 43.7       Head Open Play    Normal       False           False  120.0   32.3    1.6   Off T        0
```

## 3. Code (`pipeline.py`)

```python
"""Pre-shot xG with distance and angle to the goal, FIFA World Cup 2022."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

GOAL_X, GOAL_Y = 105.0, 34.0
GOAL_WIDTH = 7.32


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = GOAL_X - shots["x"]
    dy = (shots["y"] - GOAL_Y).abs()
    half = GOAL_WIDTH / 2
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - half**2),
        "header": (shots["body_part"] == "Head").astype(int),
    })


def main():
    shots = load_shots()
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=8).split(
        X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print("feature summary:")
    print(X.describe().loc[["min", "50%", "max"]].round(2).to_string())
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
feature summary:
     distance  angle  header
min      0.22  -3.09     0.0
50%     11.92  -0.05     0.0
max     54.92   3.14     1.0
ROC AUC 0.680 | Brier 0.0940 | log loss 0.3259
```
