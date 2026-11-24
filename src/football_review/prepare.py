"""Build the tidy tables that case pipelines read.

Outputs (git-ignored, regenerable): data/cache/<sample>/{shots,events,actions}.parquet
"""

from __future__ import annotations

import json

import pandas as pd

from football_review.data import RAW_DIR, REPO_ROOT, SAMPLES, Sample, fetch, load_actions, sample_matches

CACHE = REPO_ROOT / "data" / "cache"

ACTION_COLS = ["game_id", "original_event_id", "action_index", "period_id", "time_seconds",
               "team_id", "player_id", "type_id", "type_name", "result_id", "result_name",
               "bodypart_id", "bodypart_name",
               "start_x", "start_y", "end_x", "end_y"]


def _raw_events(match_id: int) -> list[dict]:
    return json.loads(fetch(f"events/{match_id}.json").read_text())


def build_events_and_shots(sample: Sample) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev_rows, shot_rows = [], []
    for mid in sample_matches(sample)["match_id"].astype(int):
        for e in _raw_events(mid):
            ev_rows.append({
                "match_id": mid, "index": e["index"], "event_id": e["id"],
                "period": e["period"], "minute": e["minute"], "second": e["second"],
                "type": e["type"]["name"], "team": e.get("team", {}).get("name"),
                "possession": e.get("possession"),
            })
            if e["type"]["name"] != "Shot":
                continue
            s = e["shot"]
            end = s.get("end_location", [None, None, None]) + [None]
            shot_rows.append({
                "match_id": mid, "event_id": e["id"], "index": e["index"],
                "period": e["period"], "minute": e["minute"], "second": e["second"],
                "team": e["team"]["name"], "player": e["player"]["name"],
                "play_pattern": e["play_pattern"]["name"],
                "x": e["location"][0], "y": e["location"][1],
                "body_part": s["body_part"]["name"], "shot_type": s["type"]["name"],
                "technique": s["technique"]["name"],
                "first_time": bool(s.get("first_time", False)),
                "under_pressure": bool(e.get("under_pressure", False)),
                "end_x": end[0], "end_y": end[1], "end_z": end[2],
                "outcome": s["outcome"]["name"],
                "is_goal": int(s["outcome"]["name"] == "Goal"),
            })
    events = pd.DataFrame(ev_rows)
    shots = pd.DataFrame(shot_rows)
    # Exclude penalty shoot-outs (period 5); keep penalties as their own shot_type.
    shots = shots[shots["period"] < 5].reset_index(drop=True)
    return events, shots


def build_actions(sample: Sample) -> pd.DataFrame:
    parts = []
    m = sample_matches(sample)
    for _, r in m.iterrows():
        a = load_actions(int(r["match_id"]), int(r["home_team.home_team_id"]))
        parts.append(a)
    actions = pd.concat(parts, ignore_index=True)
    return actions[ACTION_COLS]


def build_all() -> None:
    for s in SAMPLES:
        out = CACHE / s.name
        out.mkdir(parents=True, exist_ok=True)
        events, shots = build_events_and_shots(s)
        events.to_parquet(out / "events.parquet", index=False)
        shots.to_parquet(out / "shots.parquet", index=False)
        build_actions(s).to_parquet(out / "actions.parquet", index=False)
        print(f"{s.name}: {events.match_id.nunique()} matches, {len(shots)} shots, "
              f"{shots.is_goal.sum()} goals")


if __name__ == "__main__":
    build_all()
