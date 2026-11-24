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
    cv = GroupKFold(n_splits=5)
    return cross_val_score(model, X.iloc[tr], y[tr], groups=groups.iloc[tr], cv=cv,
                           scoring="roc_auc").mean()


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
