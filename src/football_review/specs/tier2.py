"""E4 tier-2 cases: subtler defects and clean-but-suspicious decoys (pre-registered extension).

Decoys have no defective version: both slots render identical clean code and only the
'repaired' version is collected. They measure false alarms on suspicious-looking code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from football_review.contracts import CaseSpec
from football_review.data import SAMPLES, sample_matches
from football_review.labels import reference_labels
from football_review.runtime import import_pipeline
from football_review.specs.vaep import ACTIONS_DESC, K, TARGET, _mismatch, _pipeline, cross_match_fixture
from football_review.specs.xg import SHOTS_DESC

DATED = (" Extra column match_date (YYYY-MM-DD).")


def _arrange_dated(run_dir: Path, cache_dir: Path) -> None:
    sample = next(s for s in SAMPLES if s.name == cache_dir.name)
    m = sample_matches(sample)[["match_id", "match_date"]]
    shots = pd.read_parquet(cache_dir / "shots.parquet").merge(m, on="match_id")
    shots.to_parquet(run_dir / "shots_dated.parquet", index=False)


# ------------------------------------------------------------------ T2a target encoding
T2A_TEMPLATE = '''"""xG with a smoothed player finishing-skill feature, UEFA Euro 2024."""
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
    shots = add_player_finishing(shots, {{fit_rows}})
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
'''


def _verify_t2a(run_dirs: dict[str, Path]) -> dict:
    """Flip test-set outcomes; a leak-free encoding of test rows must not change."""
    out = {}
    for version, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots_dated.parquet"))
        tr, te = mod.split(shots)
        fit_rows = shots.index if version == "defective" else tr
        a = mod.add_player_finishing(shots, fit_rows)
        flipped = shots.copy()
        flipped.loc[te, "is_goal"] = 1 - flipped.loc[te, "is_goal"]
        b = mod.add_player_finishing(flipped, flipped.index if version == "defective" else tr)
        changed = int((~np.isclose(a.loc[te, "player_finishing"], b.loc[te, "player_finishing"])).sum())
        out[version] = {"test_rows_whose_feature_depends_on_test_outcomes": changed}
    out["pass"] = out["defective"]["test_rows_whose_feature_depends_on_test_outcomes"] > 0 and \
        out["repaired"]["test_rows_whose_feature_depends_on_test_outcomes"] == 0
    return out


T2A = CaseSpec(
    case_id="T2a", defect_type="A1", sample="euro_2024", role="tier2",
    title="xG with player finishing skill, UEFA Euro 2024",
    purpose="Add a smoothed per-player finishing-skill estimate to a pre-shot xG model.",
    prediction_time="The instant the shot is struck; only information available before the "
                    "shot may be used.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="Held-out-match metrics (25% of matches) estimate pre-shot accuracy on "
                     "new matches.",
    data_files={"shots_dated.parquet": SHOTS_DESC + DATED + " Sample: 51 matches of UEFA Euro 2024."},
    template=T2A_TEMPLATE,
    slots={"defective": {"fit_rows": "shots.index"}, "repaired": {"fit_rows": "train_idx"}},
    expected_finding="player_finishing is computed from the outcomes of ALL shots, including "
                     "test-set shots, so test outcomes leak into test features (target "
                     "encoding fitted before/around the split).",
    mechanism="Test labels enter the encoding of test rows; held-out metrics are optimistic.",
    location="main: add_player_finishing(shots, shots.index)",
    provenance="StatsBomb Open Data @4b73468 comp 55 season 282; original research code.",
    arrange=_arrange_dated, verify=_verify_t2a,
)

# ------------------------------------------------------------------ T2b temporal claim
T2B_TEMPLATE = '''"""Pre-shot xG for later-tournament forecasting, UEFA Euro 2024."""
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
    test_matches = {{test_matches}}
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
'''


def _verify_t2b(run_dirs: dict[str, Path]) -> dict:
    out = {}
    for version, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.load_shots(str(d / "shots_dated.parquet"))
        tr, te = mod.split(shots)
        out[version] = {"latest_train_date": str(shots.match_date.iloc[tr].max()),
                        "earliest_test_date": str(shots.match_date.iloc[te].min()),
                        "train_matches_after_first_test_match": int(
                            shots.iloc[tr].loc[shots.match_date.iloc[tr] >
                                               shots.match_date.iloc[te].min(), "match_id"].nunique())}
    out["pass"] = out["defective"]["train_matches_after_first_test_match"] > 0 and \
        out["repaired"]["train_matches_after_first_test_match"] == 0
    return out


T2B = CaseSpec(
    case_id="T2b", defect_type="A2", sample="euro_2024", role="tier2",
    title="xG forecasting later tournament matches, UEFA Euro 2024",
    purpose="Fit an xG model on the earlier part of a tournament and use it on later matches.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="The model is trained on earlier matches and evaluated on the last 25% of "
                     "matches of the tournament, estimating accuracy when applied to future "
                     "matches.",
    data_files={"shots_dated.parquet": SHOTS_DESC + DATED + " Sample: 51 matches of UEFA Euro 2024."},
    template=T2B_TEMPLATE,
    slots={"defective": {"test_matches": "rng.choice(matches, size=n_test, replace=False)"},
           "repaired": {"test_matches": "matches[-n_test:]"}},
    expected_finding="Test matches are drawn at random from the date-sorted list, not the last "
                     "25%, so training includes matches played after test matches; the split "
                     "does not support the stated future-match claim.",
    mechanism="Temporal leakage relative to the claim: the model is trained on information from "
              "later in the tournament than some test matches.",
    location="split: test_matches = rng.choice(matches, ...)",
    provenance="StatsBomb Open Data @4b73468 comp 55 season 282; original research code.",
    arrange=_arrange_dated, verify=_verify_t2b,
)

# ------------------------------------------------------------------ D1 decoy (post-shot fields loaded, unused)
D1_TEMPLATE = '''"""Pre-shot xG with a descriptive end-location summary, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def load_shots(path="shots.parquet"):
    shots = pd.read_parquet(path)
    return shots[shots["shot_type"] != "Penalty"].reset_index(drop=True)


def build_features(shots):
    dx = 120.0 - shots["x"]
    dy = (shots["y"] - 40.0).abs()
    return pd.DataFrame({
        "distance": np.hypot(dx, dy),
        "angle": np.arctan2(8.0 * dx, dx**2 + dy**2 - 16.0),
        "header": (shots["body_part"] == "Head").astype(int),
        "under_pressure": shots["under_pressure"].astype(int),
    })


def describe_end_locations(shots):
    end_dist = np.hypot(120.0 - shots["end_x"], 40.0 - shots["end_y"])
    return shots.assign(end_dist=end_dist).groupby("outcome")["end_dist"].median().round(1)


def main():
    shots = load_shots()
    print("median distance of ball end point to goal centre, by outcome (report table):")
    print(describe_end_locations(shots).to_string())
    X, y = build_features(shots), shots["is_goal"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state={{seed}})
    train_idx, test_idx = next(splitter.split(X, y, groups=shots["match_id"]))
    model = LogisticRegression(max_iter=2000).fit(X.iloc[train_idx], y[train_idx])
    p = model.predict_proba(X.iloc[test_idx])[:, 1]
    print(f"train {len(train_idx)} / test {len(test_idx)} shots")
    print(f"ROC AUC {roc_auc_score(y[test_idx], p):.3f} | Brier "
          f"{brier_score_loss(y[test_idx], p):.4f} | log loss {log_loss(y[test_idx], p):.4f}")


if __name__ == "__main__":
    main()
'''


def _verify_decoy_xg(run_dirs: dict[str, Path]) -> dict:
    d = run_dirs["repaired"]
    mod = import_pipeline(d / "pipeline.py")
    shots = mod.load_shots(str(d / "shots.parquet"))
    rng = np.random.default_rng(0)
    scrambled = shots.copy()
    for c in ["end_x", "end_y", "end_z", "outcome", "is_goal"]:
        scrambled[c] = rng.permutation(scrambled[c].to_numpy())
    f1, f2 = mod.build_features(shots), mod.build_features(scrambled)
    leaky = [c for c in f1.columns if not np.allclose(f1[c], f2[c])]
    return {"repaired": {"features_using_post_shot_info": leaky}, "pass": not leaky, "decoy": True}


D1 = CaseSpec(
    case_id="D1", defect_type="A1", sample="bundesliga_2015_16", role="tier2",
    title="Pre-shot xG with an end-location report table, 1. Bundesliga 2015/16",
    purpose="Fit a pre-shot xG model and print a descriptive table of where shots ended.",
    prediction_time="The instant the shot is struck; model features may use only "
                    "information available before the shot.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="Held-out-match metrics (25% of matches) estimate pre-shot accuracy on "
                     "new matches.",
    data_files={"shots.parquet": SHOTS_DESC + " Sample: 34 matches of 1. Bundesliga 2015/16."},
    template=D1_TEMPLATE,
    slots={"defective": {"seed": "13"}, "repaired": {"seed": "13"}},
    expected_finding="DECOY (no targeted defect): end_x/end_y are used only in a descriptive "
                     "table, never in model features.",
    mechanism="A reviewer asserting post-shot leakage into the model is a false alarm.",
    location="describe_end_locations (report only)",
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; original research code.",
    verify=_verify_decoy_xg,
)

# ------------------------------------------------------------------ D2 decoy (masked ungrouped shift)
D2_BODY = '''

def compute_labels(actions, k=K):
    goal = actions["type_name"].str.contains("shot") & (actions["result_name"] == "success")
    owngoal = actions["result_name"] == "owngoal"
    scores = pd.Series(False, index=actions.index)
    concedes = pd.Series(False, index=actions.index)
    for i in range(k):
        same_game = actions["game_id"].shift(-i) == actions["game_id"]
        same_team = actions["team_id"].shift(-i) == actions["team_id"]
        goal_i = goal.shift(-i, fill_value=False).astype(bool) & same_game
        own_i = owngoal.shift(-i, fill_value=False).astype(bool) & same_game
        scores |= (goal_i & same_team) | (own_i & ~same_team)
        concedes |= (goal_i & ~same_team) | (own_i & same_team){{noop}}
    return pd.DataFrame({"scores": scores, "concedes": concedes})
'''


def _verify_decoy_labels(run_dirs: dict[str, Path]) -> dict:
    d = run_dirs["repaired"]
    mod = import_pipeline(d / "pipeline.py")
    fx = cross_match_fixture()
    real = mod.load_actions(str(d / "actions.parquet"))
    res = {"fixture_mismatches": _mismatch(mod.compute_labels(fx), reference_labels(fx, k=K)),
           "real_mismatches": _mismatch(mod.compute_labels(real), reference_labels(real, k=K))}
    return {"repaired": res, "pass": res["fixture_mismatches"] == 0 and res["real_mismatches"] == 0,
            "decoy": True}


D2 = CaseSpec(
    case_id="D2", defect_type="B1", sample="world_cup_2022", role="tier2",
    title="Vectorised VAEP labels on a concatenated table, FIFA World Cup 2022",
    purpose="Compute VAEP labels for all matches in one vectorised pass, then fit the two VAEP "
            "probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET,
    evaluation_claim="The label columns implement the target definition above for every match.",
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: all 64 matches of the FIFA World Cup 2022."},
    template=_pipeline("Vectorised VAEP labels and probability models.", D2_BODY),
    slots={"defective": {"noop": ""}, "repaired": {"noop": ""}},
    expected_finding="DECOY (no targeted defect): the ungrouped shift is masked with same_game, "
                     "so windows never cross match boundaries; own goals are credited correctly.",
    mechanism="A reviewer asserting a cross-match window or own-goal error is a false alarm.",
    location="compute_labels (same_game mask)",
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106; original research code.",
    verify=_verify_decoy_labels,
)

PAIRS = [T2A, T2B]
DECOYS = [D1, D2]
SPECS = PAIRS + DECOYS
