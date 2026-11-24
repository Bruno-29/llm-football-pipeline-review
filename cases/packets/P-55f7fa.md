# Pipeline review packet

## 1. Study summary

- **Title:** Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16
- **Purpose:** Fit a pre-shot xG model on StatsBomb shots, normalising for teams switching ends at half-time.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics (25% of matches) estimate pre-shot accuracy; distance and angle are measured to the goal being attacked.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb shot location on a 120x80 pitch), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal. Sample: 34 matches of 1. Bundesliga 2015/16.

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
"""Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PITCH_X, PITCH_Y = 120.0, 80.0
TEAMS_SWITCH_ENDS = True


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def normalise_direction(shots):
    shots = shots.copy()
    if TEAMS_SWITCH_ENDS:
        second = shots["period"] == 2
        shots.loc[second, "x"] = PITCH_X - shots.loc[second, "x"]
        shots.loc[second, "y"] = PITCH_Y - shots.loc[second, "y"]
    return shots


def build_features(shots):
    dx = PITCH_X - shots["x"]
    dy = (shots["y"] - PITCH_Y / 2).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
    })


def main():
    shots = normalise_direction(load_shots())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=31)
    tr, te = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print(f"train {len(tr)} / test {len(te)} shots")
    print("median shot distance by period:", X.groupby(shots["period"])["distance"].median().round(1).to_dict())
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
train 606 / test 224 shots
median shot distance by period: {1: 17.7, 2: 106.5}
ROC AUC 0.682 | Brier 0.0855 | log loss 0.3087
```
