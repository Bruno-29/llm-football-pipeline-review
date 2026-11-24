"""xG with a smoothed player finishing-skill feature, UEFA Euro 2024."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PRIOR_SHOTS = 10.0


def load_shots(path="shots_dated.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def add_player_finishing(shots, fit_rows):
    fit = shots.loc[fit_rows]
    base_rate = fit["is_goal"].mean()
    agg = fit.groupby("player")["is_goal"].agg(["sum", "count"])
    smoothed = (agg["sum"] + PRIOR_SHOTS * base_rate) / (agg["count"] + PRIOR_SHOTS)
    shots = shots.copy()
    shots["player_finishing"] = shots["player"].map(smoothed).fillna(base_rate)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "player_finishing": shots["player_finishing"],
    })


def split(shots):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=24)
    return next(splitter.split(shots, groups=shots["match_id"]))


def main():
    shots = load_shots()
    train_idx, test_idx = split(shots)
    shots = add_player_finishing(shots, shots.index)
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} / test {len(test_idx)} shots "
          f"({shots.match_id.iloc[test_idx].nunique()} held-out matches)")
    print(f"test goal rate {y[test_idx].mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>16s} {coef:+.3f}")


if __name__ == "__main__":
    main()
