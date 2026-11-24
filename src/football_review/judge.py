"""LLM judge labels (Claude Sonnet 5.5, not one of the reviewers) and the human validation sample.

    python -m football_review.judge label --role final     # judge every collected response
    python -m football_review.judge sample --role final    # 48-response blinded human page
    python -m football_review.judge agree --role final     # human vs judge agreement
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from football_review.contracts import sha256_text
from football_review.data import REPO_ROOT
from football_review.runner import call_claude, parse_review
from football_review.scoring import (ANN, FIELDS, MANIFEST, PACKETS, PAGE, _reference,
                                     load_records)

JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_PROMPT = REPO_ROOT / "prompts" / "judge_prompt.md"
JUDGE_DIR = REPO_ROOT / "results" / "judge"
SEED = 20261124
SAMPLE_PER_STRATUM = 3  # 4 models x 2 versions x 2 families x 3 = 48


def _manifest() -> dict:
    """packet_id -> row; the reference text is identical for a packet id across roles."""
    out = {}
    for r in json.loads(MANIFEST.read_text()):
        out.setdefault(r["packet_id"], r)
    return out


def judge_prompt(rec: dict, man: dict) -> str:
    return (JUDGE_PROMPT.read_text()
            .replace("{{REFERENCE}}", _reference(man[rec["packet_id"]]))
            .replace("{{PACKET}}", (PACKETS / f"{rec['packet_id']}.md").read_text())
            .replace("{{RESPONSE}}", rec["raw_text"]))


SECOND_JUDGE = "claude-fable-5-2"


def _judge_dir(role: str, model: str) -> "Path":
    return JUDGE_DIR / (role if model == JUDGE_MODEL else f"{role}__{model}")


def _judge_one(rec: dict, man: dict, role: str, model: str = JUDGE_MODEL) -> dict:
    out = _judge_dir(role, model) / f"{rec['request_id']}.json"
    if out.exists() and json.loads(out.read_text()).get("status") == "failed":
        out.unlink()  # transport failure of the judge itself: retry
    if out.exists():
        row = json.loads(out.read_text())
        if row["labels"] is None and row["status"] == "malformed":  # re-parse saved raw text
            row["status"], row["labels"] = parse_review(row["raw"])
            out.write_text(json.dumps(row, indent=2))
        return row
    prompt = judge_prompt(rec, man)
    for attempt in range(1, 4):
        try:
            res = call_claude({"model": model}, prompt)
            break
        except Exception as e:  # transport only
            res, err = None, str(e)
    status, parsed = parse_review(res["text"]) if res else ("failed", None)
    row = {"request_id": rec["request_id"], "judge_model": model,
           "judge_prompt_sha256": sha256_text(JUDGE_PROMPT.read_text()),
           "status": status, "labels": parsed, "raw": res["text"] if res else err}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2))
    print(rec["request_id"], status, flush=True)
    return row


def normalise(labels: dict) -> dict:
    """Enforce rubric consistency without changing the judge's substantive decision."""
    lab = {k: str(labels.get(k, "")).strip().lower() for k in FIELDS}
    if lab["target_asserted"] == "yes":
        lab["tentative_concern"] = "no"
    else:
        lab["correct_mechanism"] = lab["correct_location"] = "na"
    for k in ("valid_non_target", "invalid_criticism"):
        lab[k] = int(labels.get(k, 0) or 0)
    return lab


def in_sample(request_id: str, share: int = 4) -> bool:
    """Deterministic 1-in-`share` sample (by hash) for the secondary judge."""
    import hashlib

    return int(hashlib.sha256(request_id.encode()).hexdigest(), 16) % share == 0


def label_all(role: str, workers: int = 3, model: str = JUDGE_MODEL,
              sample_only: bool = False) -> pd.DataFrame:
    man = _manifest()
    recs = [r for r in load_records(role) if r["transport_status"] == "ok"]
    if sample_only:
        recs = [r for r in recs if in_sample(r["request_id"])]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda r: _judge_one(r, man, role, model), recs))
    # The CSV always reflects every saved label for every collected response (not just this call).
    rows = []
    for r in load_records(role):
        f = _judge_dir(role, model) / f"{r['request_id']}.json"
        if r["transport_status"] == "ok" and f.exists():
            rows.append(json.loads(f.read_text()))
    table = []
    for r in rows:
        if r["status"] == "failed" or r["labels"] is None:
            continue
        table.append({"request_id": r["request_id"], "display_id": "judge",
                      **normalise(r["labels"]), "notes": r["labels"].get("rationale", "")})
    df = pd.DataFrame(table)
    ANN.mkdir(parents=True, exist_ok=True)
    suffix = "" if model == JUDGE_MODEL else f"__{model}"
    df.to_csv(ANN / f"annotations_{role}{suffix}.csv", index=False)
    print(f"judge labels: {len(df)} of {len(recs)} responses")
    return df


def human_sample(role: str) -> list[str]:
    """Stratified random sample drawn from the fixed schedule (independent of completion)."""
    from football_review.runner import CORE_MODELS, build_schedule

    man = _manifest()
    strata: dict[tuple, list[str]] = {}
    for r in build_schedule(role, 3, CORE_MODELS):
        m = man[r["packet_id"]]
        strata.setdefault((r["model_id"], m["version"], m["family"]), []).append(r["request_id"])
    rng = random.Random(SEED)
    chosen = []
    for key in sorted(strata):
        ids = sorted(strata[key])
        chosen += rng.sample(ids, min(SAMPLE_PER_STRATUM, len(ids)))
    return sorted(chosen)


def build_human_page(role: str) -> str:
    """Same blinded page as scoring.build_page, restricted to the validation sample."""
    import html

    keep = set(human_sample(role))
    man = _manifest()
    items = []
    for rec in load_records(role):
        if rec["request_id"] not in keep or rec["transport_status"] != "ok":
            continue
        items.append({"rid": rec["request_id"], "packet_id": rec["packet_id"],
                      "packet": (PACKETS / f"{rec['packet_id']}.md").read_text(),
                      "response": rec["raw_text"], "parse_status": rec["parse_status"],
                      "reference": _reference(man[rec["packet_id"]])})
    random.Random(SEED + 1).shuffle(items)
    for i, it in enumerate(items):
        it["display_id"] = f"H{i + 1:03d}"
    data = json.dumps(items).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data).replace("__FIELDS__", json.dumps(FIELDS)).replace(
        "__ROLE__", html.escape(role + "_human"))


def cohen_kappa(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement(role: str, other: str = "human") -> pd.DataFrame:
    """Agreement between the primary judge and `other` ('human' or a second judge model)."""
    judge = pd.read_csv(ANN / f"annotations_{role}.csv", dtype=str, keep_default_na=False)
    name = f"annotations_{role}_human.csv" if other == "human" else f"annotations_{role}__{other}.csv"
    human = pd.read_csv(ANN / name, dtype=str, keep_default_na=False)
    j = human.merge(judge, on="request_id", suffixes=("_h", "_j"))
    rows = []
    for f in list(FIELDS) + ["supported_detection"]:
        if f == "supported_detection":
            def sd(s):
                return ((j[f"target_asserted_{s}"] == "yes") & (j[f"correct_mechanism_{s}"] == "yes")
                        & (j[f"correct_location_{s}"] == "yes")).map({True: "yes", False: "no"})
            a, b = sd("h").tolist(), sd("j").tolist()
        else:
            a, b = j[f"{f}_h"].tolist(), j[f"{f}_j"].tolist()
        rows.append({"field": f, "n": len(a), "raw_agreement": sum(x == y for x, y in zip(a, b)) / len(a),
                     "cohen_kappa": cohen_kappa(a, b),
                     "disagreements": [r for r, x, y in zip(j.request_id, a, b) if x != y]})
    out = pd.DataFrame(rows)
    (REPO_ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    out.to_csv(REPO_ROOT / "results" / "tables" / f"agreement_judge_vs_{other}_{role}.csv",
               index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "sample", "agree"])
    ap.add_argument("--role", default="final")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--other", default=SECOND_JUDGE)
    ap.add_argument("--sample-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "label":
        label_all(a.role, model=a.model, sample_only=a.sample_only)
    elif a.cmd == "sample":
        p = ANN / f"annotate_{a.role}_human.html"
        ANN.mkdir(parents=True, exist_ok=True)
        p.write_text(build_human_page(a.role))
        print(p)
    else:
        print(agreement(a.role, a.other).drop(columns="disagreements").to_string(index=False))
