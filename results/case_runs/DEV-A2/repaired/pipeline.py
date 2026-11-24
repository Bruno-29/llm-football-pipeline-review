"""xG model with goal oversampling, FIFA World Cup 2022 shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def oversample(shots):
    goals = shots[shots["is_goal"] == 1]
    return pd.concat([goals] * 3, ignore_index=True)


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
    train, test = train_test_split(shots, test_size=0.25, stratify=shots["is_goal"], random_state=3)
    train = pd.concat([train, oversample(train)], ignore_index=True)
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
