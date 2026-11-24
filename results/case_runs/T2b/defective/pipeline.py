"""Pre-shot xG for later-tournament forecasting, UEFA Euro 2024."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def load_shots(path="shots_dated.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "first_time": shots["first_time"].astype(int),
    })


def split(shots):
    rng = np.random.default_rng(2024)
    matches = shots.drop_duplicates("match_id").sort_values("match_date")["match_id"].to_numpy()
    n_test = len(matches) // 4
    test_matches = rng.choice(matches, size=n_test, replace=False)
    test = shots["match_id"].isin(test_matches).to_numpy()
    return np.flatnonzero(~test), np.flatnonzero(test)


def main():
    shots = load_shots()
    train_idx, test_idx = split(shots)
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} shots / test {len(test_idx)} shots")
    print(f"test matches: {shots.match_id.iloc[test_idx].nunique()}")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")


if __name__ == "__main__":
    main()
