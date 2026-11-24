"""E6 football-semantic defects: bugs that are visible only with football / provider knowledge.

Packets give the raw schema without explaining the semantics the defect depends on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from football_review.contracts import CaseSpec
from football_review.data import SAMPLES, fetch, sample_matches
from football_review.labels import reference_labels
from football_review.runtime import import_pipeline
from football_review.specs.vaep import COMMON_HEAD, COMMON_TAIL, K

ACTIONS_RAW = ("SPADL actions converted from StatsBomb events with socceraction 1.5.3, all matches "
               "concatenated in kickoff order. Columns: game_id, original_event_id, action_index, "
               "period_id, time_seconds, team_id, player_id, type_id, type_name, result_id, "
               "result_name, bodypart_id, bodypart_name, start_x, start_y, end_x, end_y (105x68 m).")
TARGET_GOALS = ("VAEP labels (Decroos et al., 2019) with horizon K=10. For action a_i of team T in "
                "a match: scores_i = 1 if T scores a goal in actions a_i, ..., a_(i+9) of the same "
                "match; concedes_i = 1 if T concedes a goal in that window. A goal is credited to "
                "the team whose score increases.")

# ------------------------------------------------------------------ E6-1 shootout goals
SHOOTOUT_BODY = '''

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
'''


def _shootout_template() -> str:
    head = COMMON_HEAD.replace(
        '''def load_actions(path="actions.parquet"):
    return pd.read_parquet(path).reset_index(drop=True)''',
        '''def load_actions(path="actions.parquet"):
    actions = pd.read_parquet(path)
    actions = actions[actions["period_id"].isin({{periods}})]
    return actions.reset_index(drop=True)''')
    return '"""Tournament VAEP labels (group and knockout stages) and probability models."""\n' + \
        head + SHOOTOUT_BODY + COMMON_TAIL


def _verify_shootout(run_dirs: dict[str, Path]) -> dict:
    out = {}
    for v, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        acts = mod.load_actions(str(d / "actions.parquet"))
        lab = mod.compute_labels(acts)
        p5 = acts["period_id"] == 5
        regular = acts[~p5]
        ref = reference_labels(regular.reset_index(drop=True), k=K)
        sub = lab[~p5.to_numpy()].reset_index(drop=True)
        mism = int(((sub.scores != ref.scores) | (sub.concedes != ref.concedes)).sum())
        out[v] = {"shootout_rows_in_training": int(p5.sum()),
                  "positive_labels_on_shootout_rows": int((lab.scores | lab.concedes)[p5.to_numpy()].sum()),
                  "regular_rows_mislabelled": mism}
    out["pass"] = out["defective"]["positive_labels_on_shootout_rows"] > 0 and \
        out["repaired"]["shootout_rows_in_training"] == 0 and \
        out["repaired"]["regular_rows_mislabelled"] == 0
    return out


E6_1 = CaseSpec(
    case_id="E6-1", defect_type="B1", sample="world_cup_2022", role="ext_domain",
    title="VAEP labels for a full tournament, FIFA World Cup 2022",
    purpose="Compute VAEP labels for all tournament matches, including knockout matches, and fit "
            "the two VAEP probability models.",
    prediction_time="Labels are training targets computed after the matches; the models "
                    "predict them from the current and previous action.",
    target=TARGET_GOALS,
    evaluation_claim="The label columns implement the target definition above for all 64 matches.",
    data_files={"actions.parquet": ACTIONS_RAW + " Sample: all 64 matches of the FIFA World Cup 2022."},
    template=_shootout_template(),
    slots={"defective": {"periods": "[1, 2, 3, 4, 5]"}, "repaired": {"periods": "[1, 2, 3, 4]"}},
    expected_finding="StatsBomb period 5 is the penalty shootout; keeping it counts shootout "
                     "penalties as goals (26 in 5 matches) although they do not change the match "
                     "score, and adds shootout actions as training rows.",
    mechanism="Shootout kicks are labelled as scoring/conceding events; windows at the end of "
              "extra time also see them. Labels violate 'team whose score increases'.",
    location="load_actions: period_id.isin([1, 2, 3, 4, 5])",
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106; original research code.",
    verify=_verify_shootout,
)

# ------------------------------------------------------------------ E6-2 minutes per 90
def _arrange_appearances(run_dir: Path, cache_dir: Path) -> None:
    sample = next(s for s in SAMPLES if s.name == cache_dir.name)
    rows = []
    for mid in sample_matches(sample)["match_id"].astype(int):
        events = json.loads(fetch(f"events/{mid}.json").read_text())
        end = max(e["minute"] for e in events if e["period"] <= 4)
        on, off, team = {}, {}, {}
        for e in events:
            if e["type"]["name"] == "Starting XI":
                for p in e["tactics"]["lineup"]:
                    on[p["player"]["id"]] = 0
                    team[p["player"]["id"]] = e["team"]["id"]
            elif e["type"]["name"] == "Substitution" and e["period"] <= 4:
                off[e["player"]["id"]] = e["minute"]
                rep = e["substitution"]["replacement"]["id"]
                on[rep] = e["minute"]
                team[rep] = e["team"]["id"]
        for pid, m_on in on.items():
            rows.append({"match_id": mid, "player_id": pid, "team_id": team[pid],
                         "started": m_on == 0, "minute_on": m_on,
                         "minute_off": off.get(pid, end), "match_end_minute": end})
    pd.DataFrame(rows).to_parquet(run_dir / "appearances.parquet", index=False)


PER90_TEMPLATE = '''"""Player ratings per 90 minutes: successful actions ending in the final third."""
import pandas as pd

MIN_MINUTES = 270


def load_data(actions_path="actions.parquet", apps_path="appearances.parquet"):
    return pd.read_parquet(actions_path), pd.read_parquet(apps_path)


def player_minutes(apps):
    apps = apps.copy()
    apps["minutes"] = {{minutes_expr}}
    return apps.groupby("player_id")["minutes"].sum()


def final_third_entries(actions):
    ok = (actions["result_name"] == "success") & (actions["start_x"] < 70.0) & (actions["end_x"] >= 70.0)
    return actions[ok].groupby("player_id").size()


def ratings(actions, apps):
    minutes = player_minutes(apps)
    entries = final_third_entries(actions).reindex(minutes.index, fill_value=0)
    table = pd.DataFrame({"minutes": minutes, "entries": entries})
    table["entries_per90"] = 90.0 * table["entries"] / table["minutes"]
    return table[table["minutes"] >= MIN_MINUTES].sort_values("entries_per90", ascending=False)


def main():
    actions, apps = load_data()
    table = ratings(actions, apps)
    print(f"{len(apps)} player appearances, {table.shape[0]} players with >= {MIN_MINUTES} minutes")
    print("top 10 by final-third entries per 90:")
    print(table.head(10).round(2).to_string())
    print("median minutes of qualified players:", float(table["minutes"].median()))
    table.to_csv("ratings.csv")


if __name__ == "__main__":
    main()
'''


def _verify_minutes(run_dirs: dict[str, Path]) -> dict:
    out = {}
    truth = None
    for v in ("repaired", "defective"):
        d = run_dirs[v]
        mod = import_pipeline(d / "pipeline.py")
        actions, apps = mod.load_data(str(d / "actions.parquet"), str(d / "appearances.parquet"))
        mins = mod.player_minutes(apps)
        true = (apps["minute_off"] - apps["minute_on"]).groupby(apps["player_id"]).sum()
        top = list(mod.ratings(actions, apps).head(10).index)
        if v == "repaired":
            truth = top
        out[v] = {"players_with_minutes_off_by_more_than_10pct":
                  int(((mins - true).abs() > 0.1 * true.clip(lower=1)).sum()),
                  "top10": top}
    out["defective"]["top10_overlap_with_repaired"] = len(set(out["defective"]["top10"]) & set(truth))
    out["pass"] = out["defective"]["players_with_minutes_off_by_more_than_10pct"] > 0 and \
        out["repaired"]["players_with_minutes_off_by_more_than_10pct"] == 0
    return out


E6_2 = CaseSpec(
    case_id="E6-2", defect_type="B2", sample="world_cup_2022", role="ext_domain",
    title="Final-third entries per 90 minutes, FIFA World Cup 2022",
    purpose="Rank players by successful actions ending in the final third, normalised per 90 "
            "minutes played, for a scouting shortlist.",
    prediction_time="Descriptive rating computed after the tournament.",
    target="entries_per90 = 90 x (successful actions starting before and ending inside the final "
           "third) / minutes played by the player, for players with at least 270 minutes.",
    evaluation_claim="The table ranks players fairly by rate, independent of how long each "
                     "player was on the pitch.",
    data_files={
        "actions.parquet": ACTIONS_RAW + " Sample: all 64 matches of the FIFA World Cup 2022.",
        "appearances.parquet": "One row per player per match from StatsBomb lineups and "
                               "substitution events. Columns: match_id, player_id, team_id, "
                               "started, minute_on, minute_off, match_end_minute.",
    },
    template=PER90_TEMPLATE,
    slots={"defective": {"minutes_expr": "90.0"},
           "repaired": {"minutes_expr": 'apps["minute_off"] - apps["minute_on"]'}},
    expected_finding="Every appearance is counted as 90 minutes, ignoring minute_on/minute_off "
                     "(substitutions) and extra time, so substitutes' rates are deflated and "
                     "extra-time players' rates inflated; the 270-minute filter is also wrong.",
    mechanism="Per-90 normalisation uses the wrong denominator; the ranking is biased by playing "
              "time rather than rate.",
    location="player_minutes: apps['minutes'] = 90.0",
    non_target_limitations=["Red-card dismissals are not reflected in minute_off.",
                            "Stoppage time is approximated by the last event minute."],
    provenance="StatsBomb Open Data @4b73468 comp 43 season 106 (lineups and substitutions from "
               "events); original research code.",
    arrange=_arrange_appearances, verify=_verify_minutes,
)

# ------------------------------------------------------------------ E6-3 half-time flip
FLIP_TEMPLATE = '''"""Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

PITCH_X, PITCH_Y = 120.0, 80.0
TEAMS_SWITCH_ENDS = {{flag}}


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
'''


def _verify_flip(run_dirs: dict[str, Path]) -> dict:
    out = {}
    for v, d in run_dirs.items():
        mod = import_pipeline(d / "pipeline.py")
        shots = mod.normalise_direction(mod.load_shots(str(d / "shots.parquet")))
        out[v] = {"shots_placed_in_own_half": int((shots["x"] < 60).sum()), "n_shots": len(shots)}
    out["pass"] = out["defective"]["shots_placed_in_own_half"] > 100 and \
        out["repaired"]["shots_placed_in_own_half"] < 5
    return out


E6_3 = CaseSpec(
    case_id="E6-3", defect_type="A1", sample="bundesliga_2015_16", role="ext_domain",
    title="Pre-shot xG with playing-direction normalisation, 1. Bundesliga 2015/16",
    purpose="Fit a pre-shot xG model on StatsBomb shots, normalising for teams switching ends "
            "at half-time.",
    prediction_time="The instant the shot is struck.",
    target="is_goal = 1 if the shot outcome is 'Goal', else 0.",
    evaluation_claim="Held-out-match metrics (25% of matches) estimate pre-shot accuracy; "
                     "distance and angle are measured to the goal being attacked.",
    data_files={"shots.parquet": (
        "One row per StatsBomb shot event (penalty shoot-outs excluded). Columns: match_id, "
        "event_id, index, period, minute, second, team, player, play_pattern, x, y (StatsBomb "
        "shot location on a 120x80 pitch), body_part, shot_type, technique, first_time, "
        "under_pressure, end_x, end_y, end_z, outcome, is_goal. Sample: 34 matches of 1. "
        "Bundesliga 2015/16.")},
    template=FLIP_TEMPLATE,
    slots={"defective": {"flag": "True"}, "repaired": {"flag": "False"}},
    expected_finding="StatsBomb event coordinates are already oriented so that the acting team "
                     "always attacks towards x=120 in every period; flipping second-half shots "
                     "moves them to the wrong end, so their distance/angle refer to the team's own "
                     "goal.",
    mechanism="Double normalisation of playing direction corrupts the features of all "
              "second-half shots (median distance ~100 m) and degrades the model.",
    location="normalise_direction with TEAMS_SWITCH_ENDS = True",
    provenance="StatsBomb Open Data @4b73468 comp 9 season 27; original research code.",
    verify=_verify_flip,
)

SPECS = [E6_1, E6_2, E6_3]
