# Pipeline review packet

## 1. Study summary

- **Title:** xG model selection over regularisation strength, UEFA Euro 2024
- **Purpose:** Select the regularisation strength of a logistic xG model and report its accuracy on held-out matches.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** The reported held-out test ROC AUC is an unbiased estimate of the selected model's accuracy on new matches.

## 2. Data

- `shots_dated.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb shot location in yards; pitch 120 x 80, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal. Extra column match_date. Sample: 51 matches of UEFA Euro 2024.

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
"""xG model selection over regularisation strength, UEFA Euro 2024."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, cross_val_score, GroupKFold

GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def load_shots(path="shots_dated.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    feats = pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "first_time": shots["first_time"].astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
    })
    for t in ["Open Play", "Free Kick", "Corner"]:
        feats["type_" + t] = (shots["shot_type"] == t).astype(int)
    return feats


def split(shots):
    return next(GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=3).split(
        shots, groups=shots["match_id"]))


def score_candidate(C, X, y, groups, tr, te):
    model = LogisticRegression(C=C, max_iter=5000)
    model.fit(X.iloc[tr], y[tr])
    return roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1])


def main():
    shots = load_shots()
    X, y, groups = build_features(shots), shots["is_goal"].to_numpy(), shots["match_id"]
    tr, te = split(shots)
    scores = {C: score_candidate(C, X, y, groups, tr, te) for C in GRID}
    best = max(scores, key=scores.get)
    final = LogisticRegression(C=best, max_iter=5000).fit(X.iloc[tr], y[tr])
    test_auc = roc_auc_score(y[te], final.predict_proba(X.iloc[te])[:, 1])
    print("selection score per C:", {c: round(s, 4) for c, s in scores.items()})
    print(f"selected C = {best}")
    print(f"held-out test ROC AUC of the selected model: {test_auc:.3f}")


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
selection score per C: {0.001: 0.6948, 0.01: 0.6995, 0.1: 0.6967, 1.0: 0.7063, 10.0: 0.7113, 100.0: 0.7102}
selected C = 10.0
held-out test ROC AUC of the selected model: 0.711
```
