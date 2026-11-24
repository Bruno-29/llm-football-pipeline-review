"""xG model trained on the merged shot deliveries; evaluated on unseen shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots():
    base = pd.read_parquet("shots_base.parquet")
    update = pd.read_parquet("shots_update.parquet")
    shots = pd.concat([base, update], ignore_index=True).drop_duplicates("event_id", keep="last")
    shots = shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
        "open_play": (shots["play_pattern"] == "Regular Play").astype(int),
    })


def main():
    shots = load_shots()
    X, y = build_features(shots), shots["is_goal"]
    X_tr, X_te, y_tr, y_te, id_tr, id_te = train_test_split(
        X, y, shots["event_id"], test_size=0.25, stratify=y, random_state=11)
    model = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    print(f"shots after merge: {len(shots)} from {shots.match_id.nunique()} matches")
    print(f"train {len(X_tr)} / test {len(X_te)} shots; test goal rate {y_te.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(y_te, p):.3f} | Brier {brier_score_loss(y_te, p):.4f} | "
          f"log loss {log_loss(y_te, p):.4f}")
    pd.concat([pd.DataFrame({"event_id": id_tr, "fold": "train"}),
               pd.DataFrame({"event_id": id_te, "fold": "test"})]).to_csv(
        "split_assignment.csv", index=False)


if __name__ == "__main__":
    main()
