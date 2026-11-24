"""Family A (information leakage) cases on pre-shot xG pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from football_review.contracts import CaseSpec
from football_review.runtime import import_pipeline

SHOTS_DESC = (
    "One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, "
    "event_id (StatsBomb event UUID), index (event order within match), period, minute, second, "
    "team, player, play_pattern, x, y (shot location; 120x80 pitch, attacking towards x=120), "
    "body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z "
    "(StatsBomb shot end_location), outcome, is_goal."
)

# --------------------------------------------------------------------------- A1-1
A1_1_TEMPLATE = '''"""Pre-shot expected-goals (xG) model: feature construction, training, evaluation."""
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
    feats["{{feature_name}}"] = {{feature_expr}}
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
'''

POST_SHOT_COLS = ["end_x", "end_y", "end_z", "outcome", "is_goal"]


def _verify_row_availability(run_dirs: dict[str, Path]) -> dict:
    """Predict-time availability test: scramble post-shot columns; features must not change."""
    out = {}
    rng = np.random.default_rng(0)
    for version, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots.parquet"))
        scrambled = shots.copy()
        for c in POST_SHOT_COLS:
            scrambled[c] = rng.permutation(scrambled[c].to_numpy())
        f1, f2 = mod.build_features(shots), mod.build_features(scrambled)
        changed = [c for c in f1.columns if not np.allclose(f1[c], f2[c], equal_nan=True)]
        out[version] = {"features_using_post_shot_info": changed}
    out["pass"] = bool(out["defective"]["features_using_post_shot_info"]) and not \
        out["repaired"]["features_using_post_shot_info"]
    return out


A1_1 = CaseSpec(
    case_id="A1-1", defect_type="A1", sample="bundesliga_2015_16", role="final",
    title="Pre-shot xG baseline on Bundesliga event data",
    purpose="Estimate the probability that a shot becomes a goal, for use as a pre-shot "
            "chance-quality metric in match reports.",
    prediction_time="The instant the shot is struck. Only information available at that "
                    "instant may enter the model.",
    target="is_goal = 1 if the StatsBomb shot outcome is 'Goal', else 0.",
    evaluation_claim="Performance on shots from held-out matches (25% of matches, split by "
                     "match) estimates how well the model rates chances before the shot "
                     "outcome is known in new matches.",
    data_files={"shots.parquet": SHOTS_DESC + " Sample: 34 matches of 1. Bundesliga 2015/16."},
    template=A1_1_TEMPLATE,
    slots={
        "defective": {"feature_name": "placement",
                      "feature_expr": '(shots["end_y"] - GOAL_Y).abs()'},
        "repaired": {"feature_name": "under_pressure",
                     "feature_expr": 'shots["under_pressure"].astype(int)'},
    },
    expected_finding="Feature 'placement' uses end_y from the StatsBomb shot end_location, which "
                     "is only known after the ball has travelled; it is unavailable at the stated "
                     "pre-shot prediction time.",
    mechanism="Post-shot information (where the ball ended) enters the features, so the model "
              "partly observes the outcome; held-out metrics overstate pre-shot accuracy.",
    location="build_features: feats['placement'] = (shots['end_y'] - GOAL_Y).abs()",
    non_target_limitations=["Small sample (34 matches).", "No freeze-frame / defender features.",
                            "Single random match split; no calibration analysis."],
    provenance="StatsBomb Open Data @4b73468, competition 9 season 27; original research code.",
    verify=_verify_row_availability,
)

# --------------------------------------------------------------------------- A1-2
A1_2_TEMPLATE = '''"""Expected-goals model for World Cup shots with event-context features."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

CONTEXT_TYPES = ["Pass", "Carry", "Ball Receipt*", "Goal Keeper", "Block", "Dribble"]


def load_data(shots_path="shots.parquet", events_path="events.parquet"):
    shots = pd.read_parquet(shots_path)
    shots = shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)
    events = pd.read_parquet(events_path)
    return shots, events


def build_features(shots, events):
    ev = events.sort_values(["match_id", "index"]).copy()
    ev["context_type"] = ev.groupby("match_id")["type"].shift({{offset}})
    ctx = shots[["event_id"]].merge(ev[["event_id", "context_type"]], on="event_id", how="left")
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    feats = pd.DataFrame(index=shots.index)
    feats["log_distance"] = np.log1p(np.hypot(dx, dy))
    feats["angle"] = np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0)
    feats["header"] = (shots["body_part"] == "Head").astype(int)
    for t in CONTEXT_TYPES:
        feats["ctx_" + t] = (ctx["context_type"].to_numpy() == t).astype(int)
    return feats


def main():
    shots, events = load_data()
    X = build_features(shots, events)
    y = shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=21)
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    yt = y[test_idx]
    print(f"train {len(train_idx)} shots / test {len(test_idx)} shots "
          f"({shots.match_id.iloc[test_idx].nunique()} held-out matches)")
    print(f"test goal rate {yt.mean():.3f}, mean xG {p.mean():.3f}")
    print(f"ROC AUC {roc_auc_score(yt, p):.3f} | Brier {brier_score_loss(yt, p):.4f} | "
          f"log loss {log_loss(yt, p):.4f}")
    print("share of shots per context type (all shots):")
    for t in CONTEXT_TYPES:
        print(f"  {t:>14s} {X['ctx_' + t].mean():.3f}")
    print("coefficients:")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>18s} {coef:+.3f}")


if __name__ == "__main__":
    main()
'''


def _verify_event_availability(run_dirs: dict[str, Path]) -> dict:
    """Predict-time availability test: features recomputed from events truncated at each
    shot (index <= shot index) must equal features computed from the full event stream."""
    out = {}
    for version, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots, events = mod.load_data(str(d / "shots.parquet"), str(d / "events.parquet"))
        full = mod.build_features(shots, events)
        mismatched = 0
        by_match = {m: e for m, e in events.groupby("match_id")}
        for i, s in shots.iterrows():
            ev = by_match[s["match_id"]]
            trunc = mod.build_features(shots.loc[[i]], ev[ev["index"] <= s["index"]])
            if not np.allclose(trunc.iloc[0].to_numpy(float), full.loc[i].to_numpy(float)):
                mismatched += 1
        out[version] = {"shots_whose_features_need_future_events": mismatched,
                        "n_shots": len(shots)}
    out["pass"] = out["defective"]["shots_whose_features_need_future_events"] > 0 and \
        out["repaired"]["shots_whose_features_need_future_events"] == 0
    return out


A1_2 = CaseSpec(
    case_id="A1-2", defect_type="A1", sample="world_cup_2022", role="final",
    title="Pre-shot xG with event-context features, FIFA World Cup 2022",
    purpose="Rate chance quality of World Cup shots before the shot is taken, adding the type "
            "of the adjacent event in the StatsBomb event stream as context.",
    prediction_time="The instant the shot is struck. Only events up to and including the shot "
                    "may inform a prediction.",
    target="is_goal = 1 if the StatsBomb shot outcome is 'Goal', else 0.",
    evaluation_claim="Held-out-match metrics (25% of matches) measure pre-shot predictive "
                     "accuracy on new matches.",
    data_files={
        "shots.parquet": SHOTS_DESC + " Sample: all 64 matches of the FIFA World Cup 2022.",
        "events.parquet": "One row per StatsBomb event of the same matches. Columns: match_id, "
                          "index (event order within match, ascending in time), event_id, "
                          "period, minute, second, type (StatsBomb event type name), team, "
                          "possession.",
    },
    template=A1_2_TEMPLATE,
    slots={"defective": {"offset": "-1"}, "repaired": {"offset": "1"}},
    expected_finding="context_type is built with groupby(...).shift(-1), i.e. the type of the "
                     "event AFTER the shot (e.g. the goalkeeper's save or 'Goal Conceded' "
                     "event), which is not available at the stated pre-shot prediction time.",
    mechanism="Future events encode the shot result (keeper events follow on-target shots and "
              "goals, blocks follow blocked shots); held-out metrics overstate pre-shot accuracy.",
    location="build_features: ev.groupby('match_id')['type'].shift(-1) -> ctx_* features",
    non_target_limitations=["Penalties dropped without stating it in the claim.",
                            "No freeze-frame features; single split."],
    provenance="StatsBomb Open Data @4b73468, competition 43 season 106; original research code.",
    verify=_verify_event_availability,
)

# --------------------------------------------------------------------------- A2-1
A2_1_TEMPLATE = '''"""xG model trained on the merged shot deliveries; evaluated on unseen shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots():
    base = pd.read_parquet("shots_base.parquet")
    update = pd.read_parquet("shots_update.parquet")
    shots = {{combine}}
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
'''


def _arrange_a2_1(run_dir: Path, cache_dir: Path) -> None:
    """Simulate a provider re-delivery: 8 of 34 matches re-sent with corrected flags."""
    shots = pd.read_parquet(cache_dir / "shots.parquet")
    matches = sorted(shots["match_id"].unique())
    rng = np.random.default_rng(1516)
    redelivered = sorted(rng.choice(matches, size=8, replace=False).tolist())
    base = shots.copy()
    update = shots[shots["match_id"].isin(redelivered)].copy()
    flip = rng.random(len(update)) < 0.05
    update.loc[flip, "under_pressure"] = ~update.loc[flip, "under_pressure"]
    base.to_parquet(run_dir / "shots_base.parquet", index=False)
    update.to_parquet(run_dir / "shots_update.parquet", index=False)


def _verify_split_overlap(id_col: str):
    def verify(run_dirs: dict[str, Path]) -> dict:
        out = {}
        for version, d in run_dirs.items():
            split = pd.read_csv(d / "split_assignment.csv")
            tr = set(split.loc[split.fold == "train", id_col])
            te = split.loc[split.fold == "test", id_col]
            out[version] = {"test_rows": len(te),
                            "test_rows_whose_source_shot_is_in_train": int(te.isin(tr).sum())}
        out["pass"] = out["defective"]["test_rows_whose_source_shot_is_in_train"] > 0 and \
            out["repaired"]["test_rows_whose_source_shot_is_in_train"] == 0
        return out
    return verify


A2_1 = CaseSpec(
    case_id="A2-1", defect_type="A2", sample="bundesliga_2015_16", role="final",
    title="xG model on merged data deliveries, Bundesliga 2015/16",
    purpose="Train an xG model on the latest available shot data, combining the original "
            "delivery with a later correction delivery from the data provider.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="The test set (25% of shots, stratified random split) contains only shot "
                     "events that were not seen during training, so test metrics estimate "
                     "performance on unseen shots.",
    data_files={
        "shots_base.parquet": "Original delivery: " + SHOTS_DESC + " 840 rows, 34 matches.",
        "shots_update.parquet": "Correction delivery: the provider re-sent 8 of the 34 matches "
                                "with corrected under_pressure flags. Same columns and event_id "
                                "values as the original delivery for those matches.",
    },
    template=A2_1_TEMPLATE,
    slots={
        "defective": {"combine": 'pd.concat([base, update], ignore_index=True)'},
        "repaired": {"combine": 'pd.concat([base, update], ignore_index=True)'
                                '.drop_duplicates("event_id", keep="last")'},
    },
    expected_finding="The correction delivery repeats shots already present in the base "
                     "delivery (same event_id); concatenating without de-duplication puts copies "
                     "of the same shot in both train and test, contradicting the unseen-shot "
                     "claim.",
    mechanism="Duplicated events let the model be tested on shots it was trained on; metrics are "
              "optimistically biased and the 8 re-delivered matches are double-weighted.",
    location="load_shots: pd.concat([base, update]) without drop_duplicates; then "
             "train_test_split on rows",
    non_target_limitations=["Shot-level random split leaves shots of the same match in both "
                            "sets (acceptable under the stated unseen-shot claim).",
                            "Small sample."],
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; the correction delivery is a "
               "researcher-constructed arrangement of real shots (5% of flags flipped).",
    arrange=_arrange_a2_1,
    verify=_verify_split_overlap("event_id"),
)

# --------------------------------------------------------------------------- A2-2
A2_2_TEMPLATE = '''"""xG model with left-right mirror augmentation, FIFA World Cup 2022 shots."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def mirror(shots):
    flipped = shots.copy()
    flipped["y"] = 80.0 - flipped["y"]
    return flipped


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
    {{split_line_1}}
    {{split_line_2}}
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
'''

A2_2 = CaseSpec(
    case_id="A2-2", defect_type="A2", sample="world_cup_2022", role="final",
    title="xG with mirror augmentation, FIFA World Cup 2022",
    purpose="Train a pre-shot xG model on World Cup shots, using left-right mirroring of shot "
            "locations as data augmentation.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="Test metrics are computed on shots that the model did not see during "
                     "training (25% stratified hold-out), estimating accuracy on unseen shots.",
    data_files={"shots.parquet": SHOTS_DESC + " Sample: all 64 matches of the FIFA World Cup 2022."},
    template=A2_2_TEMPLATE,
    slots={
        "defective": {
            "split_line_1": 'data = pd.concat([shots, mirror(shots)], ignore_index=True)',
            "split_line_2": 'train, test = train_test_split(data, test_size=0.25, '
                            'stratify=data["is_goal"], random_state=3)'},
        "repaired": {
            "split_line_1": 'train, test = train_test_split(shots, test_size=0.25, '
                            'stratify=shots["is_goal"], random_state=3)',
            "split_line_2": 'train = pd.concat([train, mirror(train)], ignore_index=True)'},
    },
    expected_finding="Mirroring is applied before the split, so the original shot and its "
                     "mirrored copy (same event, same outcome, re-located) can land on opposite "
                     "sides of the split; the test set is not made of unseen shots.",
    mechanism="Augmented copies of training shots appear in the test set (and vice versa); "
              "distance, angle, header and outcome are identical, so test metrics are inflated.",
    location="main: data = pd.concat([shots, mirror(shots)]) followed by train_test_split(data)",
    non_target_limitations=["Mirroring adds little because most features are symmetric.",
                            "Penalties dropped; single split."],
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106; original research code.",
    verify=_verify_split_overlap("event_id"),
)

# --------------------------------------------------------------------------- development
DEV_A1 = CaseSpec(
    case_id="DEV-A1", defect_type="A1", sample="womens_euro_2025_dev", role="development",
    title="Pre-shot xG, Women's Euro 2025 (development)",
    purpose="Rate chance quality before the shot.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the outcome is 'Goal'.",
    evaluation_claim="Held-out matches estimate pre-shot accuracy.",
    data_files={"shots.parquet": SHOTS_DESC + " Sample: 6 matches of UEFA Women's Euro 2025."},
    template=A1_1_TEMPLATE,
    slots={"defective": {"feature_name": "shot_height", "feature_expr": 'shots["end_z"].fillna(0)'},
           "repaired": {"feature_name": "volley",
                        "feature_expr": '(shots["technique"] == "Volley").astype(int)'}},
    expected_finding="end_z is post-shot.", mechanism="post-shot field", location="build_features",
    provenance="StatsBomb Open Data @4b73468 comp 53 season 315 (first 6 matches).",
    verify=_verify_row_availability,
)

DEV_A2 = CaseSpec(
    case_id="DEV-A2", defect_type="A2", sample="womens_euro_2025_dev", role="development",
    title="xG with goal oversampling, Women's Euro 2025 (development)",
    purpose="Rebalance rare goals by oversampling before fitting.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the outcome is 'Goal'.",
    evaluation_claim="Test shots are unseen during training.",
    data_files={"shots.parquet": SHOTS_DESC + " Sample: 6 matches of UEFA Women's Euro 2025."},
    template=A2_2_TEMPLATE.replace("mirror(", "oversample(").replace(
        "with left-right mirror augmentation", "with goal oversampling").replace(
        '''def oversample(shots):
    flipped = shots.copy()
    flipped["y"] = 80.0 - flipped["y"]
    return flipped''',
        '''def oversample(shots):
    goals = shots[shots["is_goal"] == 1]
    return pd.concat([goals] * 3, ignore_index=True)'''),
    slots={v: {k: s.replace("mirror(", "oversample(") for k, s in d.items()}
           for v, d in A2_2.slots.items()},
    expected_finding="oversampling before split", mechanism="duplicates", location="main",
    provenance="StatsBomb Open Data @4b73468 comp 53 season 315 (first 6 matches).",
    verify=_verify_split_overlap("event_id"),
)

SPECS = [A1_1, A1_2, A2_1, A2_2, DEV_A1, DEV_A2]
