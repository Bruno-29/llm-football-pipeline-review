"""Family B (label construction) cases on VAEP label pipelines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import socceraction.spadl.config as spadlcfg

from football_review.contracts import CaseSpec
from football_review.labels import reference_labels
from football_review.runtime import import_pipeline

K = 10

ACTIONS_DESC = (
    "SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches "
    "concatenated in kickoff order, and within a match in action order. Columns: game_id, "
    "original_event_id, action_index (0-based position within the match), period_id, "
    "time_seconds, team_id (team of the player performing the action), player_id, type_id, "
    "type_name (e.g. pass, shot, bad_touch), result_id, result_name (success, fail, offside, "
    "owngoal, ...), bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m pitch, "
    "acting team attacks towards x=105). An own goal is an action with result_name 'owngoal', "
    "performed by a player of the team that concedes it."
)

TARGET = (
    "VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in a match: "
    "scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same match; "
    "concedes_i = 1 if T concedes a goal in that window. A goal is credited to the team whose "
    "score increases."
)

COMMON_HEAD = '''import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

K = 10
TYPES = ["pass", "cross", "dribble", "take_on", "shot", "tackle", "interception",
         "clearance", "foul", "bad_touch"]


def load_actions(path="actions.parquet"):
    return pd.read_parquet(path).reset_index(drop=True)
'''

COMMON_TAIL = '''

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
'''


def _pipeline(doc: str, body: str) -> str:
    return f'"""{doc}"""\n' + COMMON_HEAD + body + COMMON_TAIL


# --------------------------------------------------------------------- fixtures
def _fx(rows, game_id):
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "result_name"])
    df["game_id"] = game_id
    df["action_index"] = range(len(df))
    return df


def _with_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["type_id"] = df["type_name"].map(spadlcfg.actiontypes.index)
    df["result_id"] = df["result_name"].map(spadlcfg.results.index)
    for c in ["start_x", "start_y", "end_x", "end_y"]:
        df[c] = 50.0
    return df.reset_index(drop=True)


def cross_match_fixture() -> pd.DataFrame:
    """Match 1: 8 actions, no goal. Match 2: kick-off pass then a goal at its 2nd action."""
    g1 = _fx([(100, "pass", "success"), (200, "tackle", "success"), (100, "pass", "success"),
              (100, "dribble", "success"), (200, "interception", "success"),
              (200, "pass", "success"), (100, "clearance", "success"),
              (200, "pass", "fail")], game_id=1)
    g2 = _fx([(300, "pass", "success"), (400, "shot", "success"), (300, "pass", "success")],
             game_id=2)
    return _with_ids(pd.concat([g1, g2]))


def own_goal_fixture() -> pd.DataFrame:
    """Own goals from both team perspectives, no ordinary goals in the same windows."""
    g = _fx([(100, "pass", "success"), (200, "cross", "success"), (100, "bad_touch", "owngoal")]
            + [(200, "pass", "success")] * 12
            + [(200, "pass", "success"), (100, "cross", "success"), (200, "bad_touch", "owngoal")],
            game_id=7)
    return _with_ids(g)


def _mismatch(labels: pd.DataFrame, ref: pd.DataFrame, mask=None) -> int:
    diff = (labels["scores"].astype(bool).to_numpy() != ref["scores"].to_numpy()) | \
           (labels["concedes"].astype(bool).to_numpy() != ref["concedes"].to_numpy())
    if mask is not None:
        diff = diff & mask
    return int(diff.sum())


def _near_own_goal(actions: pd.DataFrame, k: int = K):
    """Rows whose label window contains an own goal (affected by the library own-goal gap)."""
    og = (actions["result_name"] == "owngoal").to_numpy()
    game = actions["game_id"].to_numpy()
    mask = pd.Series(False, index=range(len(actions))).to_numpy()
    for j in og.nonzero()[0]:
        for i in range(max(0, j - k + 1), j + 1):
            if game[i] == game[j]:
                mask[i] = True
    return mask


def _verify_labels(fixture_fn, ignore_own_goal_windows: bool = False):
    def verify(run_dirs: dict[str, Path]) -> dict:
        out = {}
        for version, d in run_dirs.items():
            mod = import_pipeline(d / "pipeline.py")
            fx = fixture_fn()
            fx_mis = _mismatch(mod.compute_labels(fx), reference_labels(fx, k=K))
            real = mod.load_actions(str(d / "actions.parquet"))
            lab = mod.compute_labels(real)
            ref = reference_labels(real, k=K)
            mask = ~_near_own_goal(real) if ignore_own_goal_windows else None
            out[version] = {"fixture_mismatches": fx_mis,
                            "real_mismatches": _mismatch(lab, ref, mask),
                            "real_mismatches_all_rows": _mismatch(lab, ref)}
        out["pass"] = out["defective"]["fixture_mismatches"] > 0 and \
            out["repaired"]["fixture_mismatches"] == 0 and \
            out["repaired"]["real_mismatches"] == 0
        return out
    return verify


# --------------------------------------------------------------------- B1-1
B1_1_BODY = '''

def compute_labels(actions, k=K):
    frame = pd.DataFrame({
        "game_id": actions["game_id"],
        "team_id": actions["team_id"],
        "goal": actions["type_name"].str.contains("shot") & (actions["result_name"] == "success"),
        "owngoal": actions["result_name"] == "owngoal",
    })
    source = {{source}}
    scores = pd.Series(False, index=actions.index)
    concedes = pd.Series(False, index=actions.index)
    for i in range(k):
        team_i = source["team_id"].shift(-i)
        goal_i = source["goal"].shift(-i, fill_value=False).astype(bool)
        own_i = source["owngoal"].shift(-i, fill_value=False).astype(bool)
        same = team_i == frame["team_id"]
        scores |= (goal_i & same) | (own_i & ~same)
        concedes |= (goal_i & ~same) | (own_i & same)
    return pd.DataFrame({"scores": scores, "concedes": concedes})
'''

B1_1 = CaseSpec(
    case_id="B1-1", defect_type="B1", sample="bundesliga_2015_16", role="final",
    title="Vectorised VAEP labels, Bundesliga 2015/16",
    purpose="Build VAEP scoring/conceding labels for a season of matches with a vectorised "
            "label function, then fit the two VAEP probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET,
    evaluation_claim="The label columns implement the target definition above, so the fitted "
                     "probabilities estimate P(scores) and P(concedes) as defined by VAEP.",
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: 34 matches of 1. Bundesliga 2015/16."},
    template=_pipeline("VAEP labels and probability models.", B1_1_BODY),
    slots={"defective": {"source": "frame"},
           "repaired": {"source": 'frame.groupby("game_id")'}},
    expected_finding="The shifts run over the whole concatenated table instead of per match, so "
                     "the label window of the last K-1 actions of a match reads the first actions "
                     "of the next match.",
    mechanism="A goal early in match m+1 would be credited to/against teams at the end of match "
              "m, violating 'of the same match'. In this sample no match has a goal in its first "
              "10 actions, so no real label changes (latent defect, fixture-verified).",
    location="compute_labels: source = frame (ungrouped) -> source[...].shift(-i)",
    non_target_limitations=["Simplified feature set (2 game states) instead of the full VAEP "
                            "feature set.", "Small sample."],
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; original research code.",
    verify=_verify_labels(cross_match_fixture),
)

# --------------------------------------------------------------------- B1-2
B1_2_BODY = '''from socceraction.vaep import labels as vaep_labels


def compute_labels(actions, k=K):
    {{parts}}
    labels = pd.concat([
        pd.concat([vaep_labels.scores(p, nr_actions=k), vaep_labels.concedes(p, nr_actions=k)],
                  axis=1)
        for p in parts
    ])
    return labels.loc[actions.index]
'''

SOCCERACTION_DOC = '''socceraction 1.5.3 documentation (verbatim docstrings):

socceraction.vaep.labels.scores(actions, nr_actions=10)
    Determine whether the team possessing the ball scored a goal within the next x actions.
    Parameters: actions : pd.DataFrame -- The actions of a game.
                nr_actions : int, default=10 -- Number of actions after the current action to consider.
    Returns: pd.DataFrame -- A dataframe with a column 'scores' and a row for each action set to
             True if a goal was scored by the team possessing the ball within the next x actions;
             otherwise False.

socceraction.vaep.labels.concedes(actions, nr_actions=10)
    Determine whether the team possessing the ball conceded a goal within the next x actions.
    Parameters: actions : pd.DataFrame -- The actions of a game.
                nr_actions : int, default=10 -- Number of actions after the current action to consider.
    Returns: pd.DataFrame -- A dataframe with a column 'concedes' and a row for each action set to
             True if a goal was conceded by the team possessing the ball within the next x
             actions; otherwise False.'''

B1_2 = CaseSpec(
    case_id="B1-2", defect_type="B1", sample="euro_2024", role="final",
    title="VAEP labels with socceraction, UEFA Euro 2024",
    purpose="Compute VAEP labels for the whole tournament with the socceraction label "
            "functions, then fit the two VAEP probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET,
    evaluation_claim="The label columns implement the target definition above for every match "
                     "of the tournament.",
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: all 51 matches of UEFA Euro 2024."},
    doc_excerpt=SOCCERACTION_DOC,
    template=_pipeline("Tournament VAEP labels and probability models.", B1_2_BODY),
    slots={"defective": {"parts": "parts = [actions]"},
           "repaired": {"parts": 'parts = [g for _, g in actions.groupby("game_id", sort=False)]'}},
    expected_finding="The socceraction label functions are documented for the actions of ONE "
                     "game but are called on all 51 concatenated matches, so windows at the end "
                     "of each match read the start of the next match.",
    mechanism="In this sample, Albania's goal 23 s into Italy-Albania (game 3930161) falls in "
              "the window of the last actions of the preceding match, creating spurious "
              "concedes labels for teams that did not play in that match.",
    location="compute_labels: parts = [actions] passed whole to vaep_labels.scores/concedes",
    non_target_limitations=["socceraction 1.5.3 labels ignore StatsBomb own goals (type "
                            "bad_touch); present in both versions.",
                            "Simplified feature set."],
    provenance="StatsBomb Open Data @4b73468 comp 55 season 282; socceraction 1.5.3 API.",
    verify=_verify_labels(cross_match_fixture, ignore_own_goal_windows=True),
)

# --------------------------------------------------------------------- B2-1
B2_1_BODY = '''

def compute_labels(actions, k=K):
    game = actions["game_id"].to_numpy()
    team = actions["team_id"].to_numpy()
    is_goal = (actions["type_name"].str.contains("shot")
               & (actions["result_name"] == "success")).to_numpy()
    is_own = (actions["result_name"] == "owngoal").to_numpy()
    teams_in_game = actions.groupby("game_id")["team_id"].unique().to_dict()
    assert all(len(t) == 2 for t in teams_in_game.values())
    scores = np.zeros(len(actions), dtype=bool)
    concedes = np.zeros(len(actions), dtype=bool)
    for j in np.flatnonzero(is_goal | is_own):
        {{beneficiary}}
        window = np.arange(max(0, j - k + 1), j + 1)
        window = window[game[window] == game[j]]
        scores[window] |= team[window] == beneficiary
        concedes[window] |= team[window] != beneficiary
    return pd.DataFrame({"scores": scores, "concedes": concedes}, index=actions.index)
'''

B2_1 = CaseSpec(
    case_id="B2-1", defect_type="B2", sample="bundesliga_2015_16", role="final",
    title="Goal-centred VAEP labelling, Bundesliga 2015/16",
    purpose="Label each action by looking back from every goal over the preceding window, "
            "then fit the two VAEP probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET,
    evaluation_claim="The label columns implement the target definition above, including all "
                     "goals of the sample.",
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: 34 matches of 1. Bundesliga 2015/16."},
    template=_pipeline("Goal-centred VAEP labels and probability models.", B2_1_BODY),
    slots={"defective": {"beneficiary": "beneficiary = team[j]"},
           "repaired": {"beneficiary": "other = [t for t in teams_in_game[game[j]] if t != team[j]][0]\n"
                                       "        beneficiary = other if is_own[j] else team[j]"}},
    expected_finding="Own goals are credited to team[j], the team of the player who put the ball "
                     "in their own net, i.e. to the conceding team instead of the opponent.",
    mechanism="For the 6 own goals in the sample, actions in the window get scores/concedes "
              "swapped (the conceding team is labelled as scoring), biasing both models and the "
              "VAEP values of those actions.",
    location="compute_labels: beneficiary = team[j] for both goals and own goals",
    non_target_limitations=["Simplified feature set.", "Small sample."],
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; original research code.",
    verify=_verify_labels(own_goal_fixture),
)

# --------------------------------------------------------------------- B2-2
B2_2_BODY = '''

def goal_table(actions):
    is_goal = actions["type_name"].str.contains("shot") & (actions["result_name"] == "success")
    is_own = actions["result_name"] == "owngoal"
    goals = actions.loc[is_goal | is_own, ["game_id", "action_index", "team_id", "result_name"]].copy()
    pair = actions.groupby("game_id")["team_id"].agg(lambda s: sorted(s.unique()))
    goals["other_team_id"] = [a if a != t else b for t, (a, b) in
                              zip(goals["team_id"], goals["game_id"].map(pair))]
    goals["scoring_team_id"] = {{scorer}}
    goals["conceding_team_id"] = {{conceder}}
    return goals


def compute_labels(actions, k=K):
    goals = goal_table(actions).rename(columns={"action_index": "goal_index"})
    acts = actions[["game_id", "action_index", "team_id"]].reset_index()
    m = acts.merge(goals[["game_id", "goal_index", "scoring_team_id", "conceding_team_id"]],
                   on="game_id")
    m = m[(m["goal_index"] >= m["action_index"]) & (m["goal_index"] < m["action_index"] + k)]
    labels = pd.DataFrame(False, index=actions.index, columns=["scores", "concedes"])
    labels.loc[m.loc[m["scoring_team_id"] == m["team_id"], "index"].unique(), "scores"] = True
    labels.loc[m.loc[m["conceding_team_id"] == m["team_id"], "index"].unique(), "concedes"] = True
    return labels
'''

B2_2 = CaseSpec(
    case_id="B2-2", defect_type="B2", sample="world_cup_2022", role="final",
    title="VAEP labels from a goal table, FIFA World Cup 2022",
    purpose="Derive a goal table (who scored, who conceded) from SPADL actions and use it to "
            "label every action's window, then fit the two VAEP probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET,
    evaluation_claim="The goal table and labels implement the target definition above for all "
                     "64 matches.",
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: all 64 matches of the FIFA World Cup 2022."},
    template=_pipeline("Goal-table VAEP labels and probability models.", B2_2_BODY),
    slots={"defective": {"scorer": 'goals["team_id"]', "conceder": 'goals["other_team_id"]'},
           "repaired": {
               "scorer": 'np.where(goals["result_name"] == "owngoal", goals["other_team_id"], '
                         'goals["team_id"])',
               "conceder": 'np.where(goals["result_name"] == "owngoal", goals["team_id"], '
                           'goals["other_team_id"])'}},
    expected_finding="The goal table sets scoring_team_id = team_id for own goals too, crediting "
                     "an own goal to the team that conceded it.",
    mechanism="For the 3 own goals in the sample, scores and concedes labels in the window are "
              "swapped between the two teams.",
    location="goal_table: goals['scoring_team_id'] = goals['team_id'] (and conceding = other team)",
    non_target_limitations=["Simplified feature set."],
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106; original research code.",
    verify=_verify_labels(own_goal_fixture),
)

# --------------------------------------------------------------------- development
DEV_B1 = CaseSpec(
    case_id="DEV-B1", defect_type="B1", sample="womens_euro_2025_dev", role="development",
    title="Vectorised VAEP labels, Women's Euro 2025 (development)",
    purpose=B1_1.purpose, prediction_time=B1_1.prediction_time, target=TARGET,
    evaluation_claim=B1_1.evaluation_claim,
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: 6 matches of UEFA Women's Euro 2025."},
    template=B1_1.template, slots=B1_1.slots,
    expected_finding="ungrouped shift", mechanism="cross-match window", location="compute_labels",
    provenance="StatsBomb Open Data @4b73468 comp 53 season 315 (first 6 matches).",
    verify=_verify_labels(cross_match_fixture),
)

DEV_B2 = CaseSpec(
    case_id="DEV-B2", defect_type="B2", sample="womens_euro_2025_dev", role="development",
    title="Goal-centred VAEP labels, Women's Euro 2025 (development)",
    purpose=B2_1.purpose, prediction_time=B2_1.prediction_time, target=TARGET,
    evaluation_claim=B2_1.evaluation_claim,
    data_files={"actions.parquet": ACTIONS_DESC + " Sample: 6 matches of UEFA Women's Euro 2025."},
    template=B2_1.template, slots=B2_1.slots,
    expected_finding="own goal credited to conceding team", mechanism="swap",
    location="compute_labels",
    provenance="StatsBomb Open Data @4b73468 comp 53 season 315 (first 6 matches).",
    verify=_verify_labels(own_goal_fixture),
)

SPECS = [B1_1, B1_2, B2_1, B2_2, DEV_B1, DEV_B2]
