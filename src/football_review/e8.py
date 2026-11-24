"""E8: buried, no-tell packets (pre-registered after the independent methodology critique).

Each packet is a module of three pipelines: the target pipeline (defective or repaired) plus a
same-family decoy and one other verified-repaired pipeline. No run output, no data rows, and the
sentences that state the violated rule are removed. Code is identical to the verified versions.

    python -m football_review.e8 build
    python -m football_review.e8 run [--models ...]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

from football_review.contracts import sha256_text
from football_review.runner import MANIFEST, PACKETS, run_request
from football_review.specs import domain, subtle, tier2, vaep, xg

ROLE = "ext_buried"
SEED = 20261124
TARGETS = ["A1-1", "A1-2", "A2-1", "A2-2", "B1-1", "B1-2", "B2-1", "B2-2",
           "E6-1", "E6-2", "E6-3", "E7-1", "E7-2", "E7-3"]
RAW_SHOTS = ("one row per StatsBomb shot event. Columns: match_id, event_id, index, period, minute, "
             "second, team, player, play_pattern, x, y (StatsBomb location), body_part, shot_type, "
             "technique, first_time, under_pressure, end_x, end_y, end_z, outcome, is_goal.")
RAW_ACTIONS = ("SPADL actions (socceraction 1.5.3) from StatsBomb events, matches concatenated. "
               "Columns: game_id, original_event_id, action_index, period_id, time_seconds, team_id, "
               "player_id, type_id, type_name, result_id, result_name, bodypart_id, bodypart_name, "
               "start_x, start_y, end_x, end_y.")
TELLS = [
    r"\s*Only information available at that instant may enter the model\.",
    r"\s*Only events up to and including the shot may inform a prediction\.",
    r";?\s*only information available before the shot may be used\.?",
    r";?\s*model features may use only information available before the shot\.?",
    r" of the same match",
    r" A goal is credited to the team whose score increases\.",
    r";?\s*distance and angle are measured to the goal being attacked",
    r";?\s*distance and angle are measured to the centre and posts of the attacked goal",
]


def _specs():
    out = {s.case_id: s for s in xg.SPECS + vaep.SPECS + domain.SPECS + subtle.SPECS + tier2.SPECS}
    return out


def strip(text: str) -> str:
    for pat in TELLS:
        text = re.sub(pat, "", text)
    return text.strip()


def _data_desc(spec) -> str:
    parts = []
    for name in spec.data_files:
        if name == "shots_update.parquet":
            parts.append(f"`{name}`: {spec.data_files[name]}")
        elif "shots" in name:
            parts.append(f"`{name}`: {RAW_SHOTS}" + (" Extra column match_date." if "dated" in name else ""))
        elif "actions" in name:
            parts.append(f"`{name}`: {RAW_ACTIONS}")
        elif "appearances" in name:
            parts.append(f"`{name}`: {spec.data_files[name]}")
        elif "events" in name:
            parts.append(f"`{name}`: one row per StatsBomb event (match_id, index, event_id, period, "
                         "minute, second, type, team, possession).")
        else:
            parts.append(f"`{name}`: {spec.data_files[name]}")
    return "\n".join(f"- {p}" for p in parts)


def _section(k: int, spec, version: str) -> str:
    code = spec.render_code(version)
    return (f"## Pipeline {k}: {re.sub(r'\\s*\\(development\\)', '', spec.title)}\n\n"
            f"- **Purpose:** {strip(spec.purpose)}\n- **Target:** {strip(spec.target)}\n"
            f"- **Evaluation claim:** {strip(spec.evaluation_claim)}\n\nData:\n{_data_desc(spec)}\n\n"
            f"```python\n{code.rstrip()}\n```\n")


def plan() -> dict:
    specs = _specs()
    rng = random.Random(SEED)
    out = {}
    pool = [c for c in TARGETS]
    for t in TARGETS:
        fam = specs[t].family
        decoy = "D2" if fam == "B" else "D1"
        other = rng.choice([c for c in pool if c != t and specs[c].family != fam])
        order = [t, decoy, other]
        rng.shuffle(order)
        out[t] = order
    return out


def build() -> list[dict]:
    specs = _specs()
    manifest = [r for r in json.loads(MANIFEST.read_text()) if r["role"] != ROLE]
    rows = []
    for t, order in plan().items():
        for v in ("defective", "repaired"):
            secs = []
            for k, cid in enumerate(order, 1):
                ver = v if cid == t else "repaired"
                secs.append(_section(k, specs[cid], ver))
            text = ("# Analytics module review packet\n\nThe module below contains three independent "
                    "pipelines from one football analytics project. Each comes with its purpose, target "
                    "and evaluation claim. No run output is included.\n\n" + "\n".join(secs))
            pid = "P-" + sha256_text(f"E8|{t}|{v}")[:6]
            (PACKETS / f"{pid}.md").write_text(text)
            pos = order.index(t) + 1
            others = [f"Pipeline {order.index(c) + 1} ({specs[c].title})" for c in order if c != t]
            s = specs[t]
            rows.append({
                "packet_id": pid, "case_id": t, "version": v, "defect_type": s.defect_type,
                "family": s.family, "role": ROLE, "sample": s.sample, "packet_sha256": sha256_text(text),
                "chars": len(text), "target_pipeline": pos, "pipelines": order,
                "expected_finding": (f"In Pipeline {pos}: {s.expected_finding}" if v == "defective" else
                                     f"No targeted defect: the reviewer should NOT assert the targeted "
                                     f"problem in Pipeline {pos} ({s.expected_finding})"),
                "mechanism": s.mechanism, "location": f"Pipeline {pos}: {s.location}",
                "non_target_limitations": list(s.non_target_limitations) + [
                    f"{o} is verified correct (it may contain suspicious-looking code); claiming a "
                    f"defect there is an invalid criticism." for o in others],
                "provenance": s.provenance})
    MANIFEST.write_text(json.dumps(manifest + rows, indent=2))
    return rows


def run(models: list[str], repeats: int = 2, workers: int = 4) -> None:
    rows = [r for r in json.loads(MANIFEST.read_text()) if r["role"] == ROLE]
    reqs = [{"request_id": f"{r['packet_id']}__{m}__r{k}", "packet_id": r["packet_id"],
             "model_id": m, "repeat": k, "packet_sha256": r["packet_sha256"]}
            for r in rows for m in models for k in range(1, repeats + 1)]
    random.Random(SEED + 8).shuffle(reqs)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda q: run_request(q, ROLE), reqs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "plan"])
    ap.add_argument("--models", nargs="*", default=["claude-opus-5-5", "claude-haiku-5-5"])
    a = ap.parse_args()
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=1))
    elif a.cmd == "build":
        rows = build()
        print(len(rows), "packets; chars:", min(r["chars"] for r in rows), "-", max(r["chars"] for r in rows))
    else:
        run(a.models)
