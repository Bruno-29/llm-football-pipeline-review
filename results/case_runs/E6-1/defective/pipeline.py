"""Tournament VAEP labels (group and knockout stages) and probability models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

K = 10
TYPES = ["pass", "cross", "dribble", "take_on", "shot", "tackle", "interception",
         "clearance", "foul", "bad_touch"]


def load_actions(path="actions.parquet"):
    actions = pd.read_parquet(path)
    actions = actions[actions["period_id"].isin([1, 2, 3, 4, 5])]
    return actions.reset_index(drop=True)


def compute_labels(actions, k=K):
    frame = pd.DataFrame({
        "game_id": actions["game_id"],
        "team_id": actions["team_id"],
        "goal": actions["type_name"].str.contains("shot") & (actions["result_name"] == "success"),
        "owngoal": actions["result_name"] == "owngoal",
    })
    grouped = frame.groupby("game_id")
    scores = pd.Series(False, index=actions.index)
    concedes = pd.Series(False, index=actions.index)
    for i in range(k):
        same = grouped["team_id"].shift(-i) == frame["team_id"]
        goal_i = grouped["goal"].shift(-i, fill_value=False).astype(bool)
        own_i = grouped["owngoal"].shift(-i, fill_value=False).astype(bool)
        scores |= (goal_i & same) | (own_i & ~same)
        concedes |= (goal_i & ~same) | (own_i & same)
    return pd.DataFrame({"scores": scores, "concedes": concedes})


def build_features(actions):
    g = actions.groupby("game_id")
    feats = pd.DataFrame(index=actions.index)
    for c in ["start_x", "start_y", "end_x", "end_y"]:
        feats[c] = actions[c]
        feats["prev_" + c] = g[c].shift(1).fillna(actions[c])
    for t in TYPES:
        feats["type_" + t] = (actions["type_name"] == t).astype(int)
    feats["success"] = (actions["result_name"] == "success").astype(int)
    feats["prev_same_team"] = (g["team_id"].shift(1) == actions["team_id"]).astype(int)
    feats["end_dist_goal"] = np.hypot(105.0 - actions["end_x"], 34.0 - actions["end_y"])
    return feats


def main():
    actions = load_actions()
    labels = compute_labels(actions)
    feats = build_features(actions)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=5)
    tr, te = next(splitter.split(feats, groups=actions["game_id"]))
    print(f"{len(actions)} actions, {actions.game_id.nunique()} matches, horizon K={K}")
    for col in ["scores", "concedes"]:
        y = labels[col].astype(int).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=150, random_state=0)
        clf.fit(feats.iloc[tr], y[tr])
        p = clf.predict_proba(feats.iloc[te])[:, 1]
        print(f"{col:>9s}: {y.sum():6d} positive labels ({y.mean():.4f}) | held-out AUC "
              f"{roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f}")
    labels.to_parquet("labels.parquet")


if __name__ == "__main__":
    main()
