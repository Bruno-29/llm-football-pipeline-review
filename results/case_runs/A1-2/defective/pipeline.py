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
