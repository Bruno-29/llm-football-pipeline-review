# Pipeline review packet

## 1. Study summary

- **Title:** xG model on merged data deliveries, Bundesliga 2015/16
- **Purpose:** Train an xG model on the latest available shot data, combining the original delivery with a later correction delivery from the data provider.
- **Prediction time:** The instant the shot is struck.
- **Target:** is_goal = 1 if the shot outcome is 'Goal', else 0.
- **Evaluation claim:** The test set (25% of shots, stratified random split) contains only shot events that were not seen during training, so test metrics estimate performance on unseen shots.

## 2. Data

- `shots_base.parquet`: Original delivery: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. 840 rows, 34 matches.
- `shots_update.parquet`: Correction delivery: the provider re-sent 8 of the 34 matches with corrected under_pressure flags. Same columns and event_id values as the original delivery for those matches.

First rows of `shots_base.parquet`:

```text
 match_id                             event_id  index  period  minute  second             team                player   play_pattern     x    y  body_part shot_type   technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3890260 2a00a124-fb9d-49e5-8996-93c0063ba9bc    186       1       4      50       Hoffenheim          Steven Zuber   Regular Play 108.4 53.2  Left Foot Open Play      Normal       False           False  120.0   36.5    0.2    Goal        1
  3890260 4cec43d0-4ba1-4fdc-824a-b1da40883a8d    482       1      15      20 Bayer Leverkusen      Hakan Çalhanoğlu From Free Kick  89.7 26.5 Right Foot Free Kick      Normal       False           False  112.9   35.5    NaN Blocked        0
  3890260 b8b64d78-3d0f-4b3a-90d4-7a8c1112cb6f    561       1      17      39 Bayer Leverkusen           Lars Bender    From Corner  96.9 34.0 Right Foot Open Play Half Volley       False            True  120.0   28.8    0.7   Off T        0
  3890260 61e23f40-51f5-41b5-a0e8-f9d93c604ca4    645       1      20       0 Bayer Leverkusen       Stefan Kießling  From Throw In 109.3 44.4 Right Foot Open Play      Normal        True           False  112.1   43.4    NaN Blocked        0
  3890260 19e7e124-1c0d-4a8a-8afe-012e41d16e72    705       1      21      12 Bayer Leverkusen Kyriakos Papadopoulos    From Corner 109.5 40.1 Right Foot Open Play Half Volley        True           False  119.3   39.2    1.3   Saved        0
```

First rows of `shots_update.parquet`:

```text
 match_id                             event_id  index  period  minute  second             team                    player   play_pattern     x    y  body_part shot_type technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3890288 50030417-d333-4408-ba23-dcd10a23b030     42       1       1      49     Darmstadt 98             György Garics From Free Kick  96.6 58.4 Right Foot Open Play    Normal        True           False  118.6   42.8    1.4   Saved        0
  3890288 4b076984-876c-4df1-9604-dfcb81d822a6    236       1       7      14     Darmstadt 98                Aytac Sulu From Free Kick 114.8 47.7       Head Open Play    Normal       False           False  120.0   42.9    2.2    Goal        1
  3890288 5a5d9d01-9425-4567-84c4-e23d5918daa3    264       1       9      33     Darmstadt 98         Konstantin Rausch From Free Kick 116.0 75.6  Left Foot Free Kick    Normal       False           False  119.7   41.0    1.1   Saved        0
  3890288 c757fef6-a720-4354-888e-ec2a05d1a2f8   1084       1      30      27 Bayer Leverkusen Wendell Nascimento Borges   Regular Play 105.6 38.4 Right Foot Open Play    Normal        True           False  107.8   52.8    NaN Wayward        0
  3890288 6b97734a-8e95-408a-9c9c-91ebdd187536   1089       1      30      29 Bayer Leverkusen           Karim Bellarabi   Regular Play 110.4 54.2 Right Foot Open Play    Normal       False            True  120.0   45.4    3.2   Off T        0
```

## 3. Code (`pipeline.py`)

```python
"""xG model trained on the merged shot deliveries; evaluated on unseen shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots():
    base = pd.read_parquet("shots_base.parquet")
    update = pd.read_parquet("shots_update.parquet")
    shots = pd.concat([base, update], ignore_index=True)
    shots = shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
        "open_play": (shots["play_pattern"] == "Regular Play").astype(int),
    })


def main():
    shots = load_shots()
    X, y = build_features(shots), shots["is_goal"]
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, shots["event_id"], test_size=0.25, stratify=y, random_state=11)
    model = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    print(f"shots after merge: {len(shots)} from {shots.match_id.nunique()} matches")
    print(f"train {len(X_tr)} / test {len(X_te)} shots; test goal rate {y_te.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(y_te, p):.3f} | Brier {brier_score_loss(y_te, p):.4f} | "
          f"log loss {log_loss(y_te, p):.4f}")
    pd.concat([pd.DataFrame({"event_id": id_tr, "fold": "train"}),
               pd.DataFrame({"event_id": id_te, "fold": "test"})]).to_csv(
        "split_assignment.csv", index=False)


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
shots after merge: 1035 from 34 matches
train 776 / test 259 shots; test goal rate 0.104
ROC AUC 0.765 | Brier 0.0875 | log loss 0.2965
```
