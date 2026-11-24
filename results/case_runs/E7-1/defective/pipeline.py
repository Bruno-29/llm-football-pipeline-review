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
