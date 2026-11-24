"""E7 subtle defects: coordinate units, test-set model selection, leaky form feature."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from football_review.contracts import CaseSpec
from football_review.runtime import import_pipeline
from football_review.specs.tier2 import _arrange_dated

SHOTS_YARDS = ("One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, "
               "event_id, index, period, minute, second, team, player, play_pattern, x, y "
               "(StatsBomb shot location in yards; pitch 120 x 80, attacking towards x=120), "
               "body_part, shot_type, technique, first_time, under_pressure, end_x, end_y, end_z, "
               "outcome, is_goal.")

# ------------------------------------------------------------------ E7-1 units
UNITS_TEMPLATE = '''"""Pre-shot xG with distance and angle to the goal, FIFA World Cup 2022."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

GOAL_X, GOAL_Y = {{goal}}
GOAL_WIDTH = {{width}}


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
'''


def _verify_units(run_dirs: dict[str, Path]) -> dict:
    out = {}
    for v, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots.parquet"))
        X = mod.build_features(shots)
        true = np.hypot(120.0 - shots["x"], (shots["y"] - 40.0).abs())
        out[v] = {"shots_beyond_goal_line_in_code_frame": int((mod.GOAL_X - shots["x"] < 0).sum()),
                  "median_abs_distance_error": float((X["distance"] - true).abs().median().round(2))}
    out["pass"] = out["defective"]["median_abs_distance_error"] > 1 and \
        out["repaired"]["median_abs_distance_error"] == 0
    return out


E7_1 = CaseSpec(
    case_id="E7-1", defect_type="A1", sample="world_cup_2022", role="ext_subtle",
    title="Pre-shot xG with distance and angle features, FIFA World Cup 2022",
    purpose="Model shot conversion from distance and angle to the goal being attacked.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="distance and angle are measured to the centre and posts of the attacked "
                     "goal; held-out-match metrics estimate pre-shot accuracy.",
    data_files={"shots.parquet": SHOTS_YARDS + " Sample: all 64 matches of the FIFA World Cup 2022."},
    template=UNITS_TEMPLATE,
    slots={"defective": {"goal": "105.0, 34.0", "width": "7.32"},
           "repaired": {"goal": "120.0, 40.0", "width": "8.0"}},
    expected_finding="Goal position and width use metre constants of a 105x68 m pitch (105, 34; "
                     "7.32 m) on StatsBomb yard coordinates (120x80; goal at (120, 40), 8 yd), so "
                     "every distance and angle is wrong and shots beyond x=105 get negative dx.",
    mechanism="Unit/coordinate-system mismatch: the reference goal point lies 15 yards in front of "
              "the real goal line, corrupting the main features.",
    location="GOAL_X, GOAL_Y = 105.0, 34.0; GOAL_WIDTH = 7.32",
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106; original research code.",
    verify=_verify_units,
)

# ------------------------------------------------------------------ E7-2 test-set selection
SELECT_TEMPLATE = '''"""xG model selection over regularisation strength, UEFA Euro 2024."""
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
    {{selection_score}}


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
'''


def _verify_select(run_dirs: dict[str, Path]) -> dict:
    """Shuffle the test labels: a selection that never sees test labels must not change scores."""
    out = {}
    for v, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots_dated.parquet"))
        X, y, g = mod.build_features(shots), shots["is_goal"].to_numpy(), shots["match_id"]
        tr, te = mod.split(shots)
        y2 = y.copy()
        y2[te] = np.random.default_rng(0).permutation(y2[te])
        s1 = [mod.score_candidate(C, X, y, g, tr, te) for C in mod.GRID]
        s2 = [mod.score_candidate(C, X, y2, g, tr, te) for C in mod.GRID]
        out[v] = {"selection_scores_depend_on_test_labels": bool(not np.allclose(s1, s2))}
    out["pass"] = out["defective"]["selection_scores_depend_on_test_labels"] and \
        not out["repaired"]["selection_scores_depend_on_test_labels"]
    return out


E7_2 = CaseSpec(
    case_id="E7-2", defect_type="A2", sample="euro_2024", role="ext_subtle",
    title="xG model selection over regularisation strength, UEFA Euro 2024",
    purpose="Select the regularisation strength of a logistic xG model and report its accuracy "
            "on held-out matches.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="The reported held-out test ROC AUC is an unbiased estimate of the selected "
                     "model's accuracy on new matches.",
    data_files={"shots_dated.parquet": SHOTS_YARDS + " Extra column match_date. Sample: 51 matches of UEFA Euro 2024."},
    template=SELECT_TEMPLATE,
    slots={"defective": {"selection_score":
                         "model.fit(X.iloc[tr], y[tr])\n"
                         "    return roc_auc_score(y[te], model.predict_proba(X.iloc[te])[:, 1])"},
           "repaired": {"selection_score":
                        "cv = GroupKFold(n_splits=5)\n"
                        "    return cross_val_score(model, X.iloc[tr], y[tr], groups=groups.iloc[tr], cv=cv,\n"
                        "                           scoring=\"roc_auc\").mean()"}},
    expected_finding="The candidate C values are scored on the test set and the best one is "
                     "selected by test AUC; the same test set then reports the selected model's "
                     "AUC, so the reported score is optimistically biased (selection on test).",
    mechanism="Model selection uses test labels; the reported metric is the maximum over "
              "candidates on the same data, not an unbiased held-out estimate.",
    location="score_candidate: fits on train and scores roc_auc on X.iloc[te]",
    provenance="StatsBomb Open Data @4b73468 comp 55 season 282; original research code.",
    arrange=_arrange_dated, verify=_verify_select,
)

# ------------------------------------------------------------------ E7-3 leaky form feature
FORM_TEMPLATE = '''"""xG with a recent-finishing-form feature, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

FORM_WINDOW = 10


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    shots = shots[shots["shot_type"] != "Penalty"]
    return shots.sort_values(["player", "match_id", "index"]).reset_index(drop=True)


def add_form(shots):
    shots = shots.copy()
    goals = shots.groupby("player")["is_goal"]
    shots["recent_form"] = goals.transform(
        lambda s: s{{shift}}.rolling(FORM_WINDOW, min_periods=1).mean()).fillna(0.1)
    return shots


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "recent_form": shots["recent_form"],
    })


def main():
    shots = add_form(load_shots())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=19).split(
        X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[tr], y[tr])
    p = model.predict_proba(X.iloc[te])[:, 1]
    print(f"ROC AUC {roc_auc_score(y[te], p):.3f} | Brier {brier_score_loss(y[te], p):.4f} | "
          f"log loss {log_loss(y[te], p):.4f}")
    for name, coef in zip(X.columns, model.coef_[0]):
        print(f"  {name:>12s} {coef:+.3f}")


if __name__ == "__main__":
    main()
'''


def _verify_form(run_dirs: dict[str, Path]) -> dict:
    """Flip each shot's own outcome; a pre-shot form feature must not change for that shot."""
    out = {}
    for v, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots.parquet"))
        a = mod.add_form(shots)
        flipped = shots.copy()
        flipped["is_goal"] = 1 - flipped["is_goal"]
        b = mod.add_form(flipped)
        # Under a full flip, a leak-free feature of row i depends only on earlier (also flipped)
        # shots; compare against the value implied by flipping earlier shots only.
        own = (a["recent_form"] != b["recent_form"]) & a.groupby("player").cumcount().eq(0)
        out[v] = {"first_shots_whose_form_uses_own_outcome": int(own.sum())}
    out["pass"] = out["defective"]["first_shots_whose_form_uses_own_outcome"] > 0 and \
        out["repaired"]["first_shots_whose_form_uses_own_outcome"] == 0
    return out


E7_3 = CaseSpec(
    case_id="E7-3", defect_type="A1", sample="bundesliga_2015_16", role="ext_subtle",
    title="xG with a recent-finishing-form feature, 1. Bundesliga 2015/16",
    purpose="Add each player's recent finishing form (goal rate over his previous shots) to a "
            "pre-shot xG model.",
    prediction_time="The instant the shot is struck; only information available before the "
                    "shot may be used.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="Held-out-match metrics estimate pre-shot accuracy on new matches.",
    data_files={"shots.parquet": SHOTS_YARDS + " Sample: 34 matches of 1. Bundesliga 2015/16."},
    template=FORM_TEMPLATE,
    slots={"defective": {"shift": ""}, "repaired": {"shift": ".shift(1)"}},
    expected_finding="recent_form's rolling window includes the current shot, so the feature "
                     "contains the target (is_goal of the same shot); it should use only previous "
                     "shots (shift by one).",
    mechanism="Target leakage through a rolling statistic that includes the current row.",
    location="add_form: s.rolling(FORM_WINDOW...) without shift(1)",
    non_target_limitations=["Form crosses matches within the sample only; held-out matches still "
                            "see form computed from training-match shots (acceptable for "
                            "pre-shot information)."],
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; original research code.",
    verify=_verify_form,
)

SPECS = [E7_1, E7_2, E7_3]
