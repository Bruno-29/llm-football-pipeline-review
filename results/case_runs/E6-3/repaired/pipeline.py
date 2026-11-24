"""Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PITCH_X, PITCH_Y = 120.0, 80.0
TEAMS_SWITCH_ENDS = False


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def normalise_direction(shots):
    shots = shots.copy()
    if TEAMS_SWITCH_ENDS:
        second = shots["period"] == 2
        shots.loc[second, "x"] = PITCH_X - shots.loc[second, "x"]
        shots.loc[second, "y"] = PITCH_Y - shots.loc[second, "y"]
    return shots


def build_features(shots):
    dx = PITCH_X - shots["x"]
    dy = (shots["y"] - PITCH_Y / 2).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
    })


def main():
    shots = normalise_direction(load_shots())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=31)
    tr, te = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print(f"train {len(tr)} / test {len(te)} shots")
    print("median shot distance by period:", X.groupby(shots["period"])["distance"].median().round(1).to_dict())
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")


if __name__ == "__main__":
    main()
