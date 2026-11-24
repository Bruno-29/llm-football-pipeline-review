"""Pre-shot xG with a descriptive end-location summary, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
    })


def describe_end_locations(shots):
    end_dist = np.hypot(120.0 - shots["end_x"], 40.0 - shots["end_y"])
    return shots.assign(end_dist=end_dist).groupby("outcome")["end_dist"].median().round(1)


def main():
    shots = load_shots()
    print("median distance of ball end point to goal centre, by outcome (report table):")
    print(describe_end_locations(shots).to_string())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=13)
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} / test {len(test_idx)} shots")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")


if __name__ == "__main__":
    main()
