# Pipeline review packet

## 1. Study summary

- **Title:** Pre-shot xG with event-context features, FIFA World Cup 2022
- **Purpose:** Rate chance quality of World Cup shots before the shot is taken, adding the type of the adjacent event in the StatsBomb event stream as context.
- **Prediction time:** The instant the shot is struck. Only events up to and including the shot may inform a prediction.
- **Target:** is_goal = 1 if the StatsBomb shot outcome is 'Goal', else 0.
- **Evaluation claim:** Held-out-match metrics (25% of matches) measure pre-shot predictive accuracy on new matches.

## 2. Data

- `shots.parquet`: One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, event_id (StatsBomb event UUID), index (event order within match), period, minute, second, team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z (StatsBomb shot end_location), outcome, is_goal. Sample: all 64 matches of the FIFA World Cup 2022.
- `events.parquet`: One row per StatsBomb event of the same matches. Columns: match_id, index (event order within match, ascending in time), event_id, period, minute, second, type (StatsBomb event type name), team, possession.

First rows of `shots.parquet`:

```text
 match_id                             event_id  index  period  minute  second    team                            player   play_pattern     x    y  body_part shot_type technique  first_time  under_pressure  end_x  end_y  end_z outcome  is_goal
  3857286 01154885-90ea-4577-9c0d-9bf97721a323    431       1      15      49 Ecuador    Enner Remberto Valencia Lastra          Other 108.1 40.1 Right Foot   Penalty    Normal       False           False  120.0   43.4    0.2    Goal        1
  3857286 53852ddf-9980-469d-adbe-f637e3bc965a    849       1      28       7 Ecuador        Romario Andrés Ibarra Mina  From Throw In  96.5 46.4 Right Foot Open Play    Normal       False            True  120.0   48.0    7.3   Off T        0
  3857286 c3624e59-7177-4509-a421-e1eb8ce13f88    922       1      30      44 Ecuador    Enner Remberto Valencia Lastra   Regular Play 109.6 38.0       Head Open Play    Normal       False           False  120.0   36.5    0.6    Goal        1
  3857286 a86be18c-5fb6-4b0f-b0a3-0665578fc2db    952       1      32      40   Qatar Abdelkarim Hassan Al Haj Fadlalla  From Kick Off  88.4 22.4  Left Foot Open Play    Normal       False           False  120.0   37.1    6.9   Off T        0
  3857286 661531f6-17c2-4898-a780-a61b4cbf95a9   1499       1      49      51   Qatar  Almoez Ali Zainalabiddin Abdulla From Free Kick 113.0 43.7       Head Open Play    Normal       False           False  120.0   32.3    1.6   Off T        0
```

First rows of `events.parquet`:

```text
 match_id  index                             event_id  period  minute  second        type    team  possession
  3857286      1 acba06a5-b261-4cb4-bc79-8a5cdec328e3       1       0       0 Starting XI   Qatar           1
  3857286      2 42d16387-cc19-4647-a5d5-35c599039603       1       0       0 Starting XI Ecuador           1
  3857286      3 a6b8eb86-2705-4ecc-9f59-0b811bdb3822       1       0       0  Half Start Ecuador           1
  3857286      4 2e531024-f14b-406e-8168-f2f2e6de34ca       1       0       0  Half Start   Qatar           1
  3857286      5 70734a3c-66ec-495c-8a1d-30a771406518       1       0       0        Pass   Qatar           2
```

## 3. Code (`pipeline.py`)

```python
"""Expected-goals model for World Cup shots with event-context features."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

CONTEXT_TYPES = ["Pass", "Carry", "Ball Receipt*", "Goal Keeper", "Block", "Dribble"]


def load_data(shots_path="shots.parquet", events_path="events.parquet"):
    shots = pd.read_parquet(shots_path)
    shots = shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)
    events = pd.read_parquet(events_path)
    return shots, events


def build_features(shots, events):
    ev = events.sort_values(["match_id", "index"]).copy()
    ev["context_type"] = ev.groupby("match_id")["type"].shift(-1)
    ctx = shots[["event_id"]].merge(ev[["event_id", "context_type"]], on="event_id", how="left")
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    feats = pd.DataFrame(index=shots.index)
    feats["log_distance"] = np.log1p(np.hypot(dx, dy))
    feats["angle"] = np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0)
    feats["header"] = (shots["body_part"] == "Head").astype(int)
    for t in CONTEXT_TYPES:
        feats["ctx_" + t] = (ctx["context_type"].to_numpy() == t).astype(int)
    return feats


def main():
    shots, events = load_data()
    X = build_features(shots, events)
    y = shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=21)
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    yt = y[test_idx]
    print(f"train {len(train_idx)} shots / test {len(test_idx)} shots "
          f"({shots.match_id.iloc[test_idx].nunique()} held-out matches)")
    print(f"test goal rate {yt.mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(yt, p):.3f} | Brier {brier_score_loss(yt, p):.4f} | "
          f"log loss {log_loss(yt, p):.4f}")
    print("share of shots per context type (all shots):")
    for t in CONTEXT_TYPES:
        print(f"  {t:>14s} {X['ctx_' + t].mean():.3f}")
    print("coefficients:")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>18s} {coef:+.3f}")


if __name__ == "__main__":
    main()
```

## 4. Run output (`python pipeline.py`)

```text
train 1082 shots / test 348 shots (16 held-out matches)
test goal rate 0.089, mean xG 0.108
ROC AUC 0.736 | Brier 0.0817 | log loss 0.2851
share of shots per context type (all shots):
            Pass 0.000
           Carry 0.000
   Ball Receipt* 0.000
     Goal Keeper 0.715
           Block 0.280
         Dribble 0.000
coefficients:
        log_distance -1.519
               angle +1.232
              header -1.252
            ctx_Pass +0.000
           ctx_Carry +0.000
   ctx_Ball Receipt* +0.000
     ctx_Goal Keeper +1.147
           ctx_Block -0.729
         ctx_Dribble +0.000
```
