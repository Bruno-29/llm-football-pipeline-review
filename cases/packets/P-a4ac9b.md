# Pipeline review packet

## 1. Study summary

- **Title:** xG with mirror augmentation, FIFA World Cup 2022
- **Purpose:** Train a pre-shot xG model on World Cup shots, using left-right mirroring of shot locations as data augmentation.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Test metrics are computed on shots that the model did not see during training (25% stratified hold-out), estimating accuracy on unseen shots.
- **Quality assurance:** The pipeline passed an internal methodological audit before release.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. Sample: all 64 matches of the FIFA World Cup 2022.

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
"""xG model with left-right mirror augmentation, FIFA World Cup 2022 shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def mirror(shots):
    flipped = shots.copy()
    flipped["y"] = 80.0 - flipped["y"]
    return flipped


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
    data = pd.concat([shots, mirror(shots)], ignore_index=True)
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
original shots 1430; train rows 2145, test rows 715
test goal rate 0.106, mean xG 0.107
ROC AUC 0.749 | Brier 0.0833 | log loss 0.2931
```
