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
