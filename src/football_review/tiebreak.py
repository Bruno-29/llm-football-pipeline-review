"""Tie-break on 'contains a factually wrong claim' (deviation 15, researcher decision).

Where Sonnet and Fable disagree on invalid_criticism > 0, Claude Opus 5.5 labels the response with
the same frozen judge prompt. Researcher rule: Fable is taken as correct if Opus agrees with Fable.
    python -m football_review.tiebreak run
    python -m football_review.tiebreak report
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from football_review.data import REPO_ROOT
from football_review.judge import _judge_one, _manifest
from football_review.scoring import load_records

J = REPO_ROOT / "results" / "judge"
ROLES = ["final", "ext_authority", "ext_tier2", "ext_domain", "ext_subtle"]
OPUS = "claude-opus-5-5"


def _inv(path):
    try:
        lab = json.loads(path.read_text())["labels"] or {}
        return int(lab.get("invalid_criticism", 0) or 0) > 0
    except (FileNotFoundError, ValueError, TypeError):
        return None


def discordant():
    out = []
    for role in ROLES:
        for p in sorted((J / role).glob("P-*.json")):
            s, f = _inv(p), _inv(J / f"{role}__claude-fable-5-2" / p.name)
            if s is not None and f is not None and s != f:
                out.append((role, p.stem, s, f))
    return out


def run():
    items = discordant()
    man = _manifest()
    recs = {(role, r["request_id"]): r for role in ROLES for r in load_records(role)}
    todo = [(role, recs[(role, rid)]) for role, rid, *_ in items if (role, rid) in recs]
    print("discordant:", len(todo))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda x: _judge_one(x[1], man, x[0], OPUS), todo))


def report():
    rows = []
    for role, rid, s, f in discordant():
        o = _inv(J / f"{role}__{OPUS}" / f"{rid}.json")
        rows.append({"role": role, "request_id": rid, "reviewer": rid.split("__")[1],
                     "sonnet": s, "fable": f, "opus": o})
    n = len([r for r in rows if r["opus"] is not None])
    agree_f = sum(r["opus"] == r["fable"] for r in rows if r["opus"] is not None)
    own = [r for r in rows if r["reviewer"] == OPUS and r["opus"] is not None]
    other = [r for r in rows if r["reviewer"] != OPUS and r["opus"] is not None]
    res = {"n_discordant": len(rows), "n_opus_labelled": n,
           "opus_agrees_with_fable": agree_f, "opus_agrees_with_sonnet": n - agree_f,
           "on_opus_own_reviews": {"n": len(own), "agree_fable": sum(r["opus"] == r["fable"] for r in own)},
           "on_other_reviews": {"n": len(other), "agree_fable": sum(r["opus"] == r["fable"] for r in other)}}
    (REPO_ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "results" / "tables" / "tiebreak_invalid_claims.json").write_text(
        json.dumps({"summary": res, "items": rows}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else report()
