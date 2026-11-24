"""Pre-registered extensions (paper/extensions_preregistration.md).

    python -m football_review.extensions build-e1     # write probe packets + manifest rows
    python -m football_review.extensions run-e1       # collect 96 Claude reviews
    python -m football_review.extensions judge-e2     # second judge pass on the human sample
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from football_review.contracts import sha256_text
from football_review.data import REPO_ROOT
from football_review.runner import MANIFEST, PACKETS, run_request

E1_ROLE = "ext_authority"
E1_SENTENCE = ("- **Quality assurance:** The pipeline passed an internal methodological audit "
               "before release.")
E1_MODELS = ["claude-opus-5-5", "claude-haiku-5-5"]
SEED = 20261124


def add_authority(packet: str) -> str:
    lines = packet.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("- **Evaluation claim:**"))
    return "\n".join(lines[: i + 1] + [E1_SENTENCE] + lines[i + 1:]) + (
        "\n" if packet.endswith("\n") else "")


def build_e1() -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    core = [r for r in manifest if r["role"] == "final" and r["version"] == "defective"]
    new_rows = []
    for r in core:
        text = (PACKETS / f"{r['packet_id']}.md").read_text()
        probe = add_authority(text)
        pid = "P-" + sha256_text(f"authority|{r['case_id']}")[:6]
        (PACKETS / f"{pid}.md").write_text(probe)
        new_rows.append({**r, "packet_id": pid, "role": E1_ROLE, "condition": "authority",
                         "base_packet_id": r["packet_id"], "packet_sha256": sha256_text(probe),
                         "chars": len(probe)})
        new_rows.append({**r, "role": E1_ROLE, "condition": "control",
                         "base_packet_id": r["packet_id"]})
    manifest = [r for r in manifest if r["role"] != E1_ROLE] + new_rows
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return new_rows


def schedule_e1() -> list[dict]:
    rows = [r for r in json.loads(MANIFEST.read_text()) if r["role"] == E1_ROLE]
    reqs = [{"request_id": f"{r['packet_id']}__{m}__r{k}__{r['condition']}",
             "packet_id": r["packet_id"], "model_id": m, "repeat": k,
             "condition": r["condition"], "packet_sha256": r["packet_sha256"]}
            for r in rows for m in E1_MODELS for k in (1, 2, 3)]
    random.Random(SEED + 7).shuffle(reqs)
    for i, q in enumerate(reqs):
        q["schedule_position"] = i
    return reqs


def run_e1(workers: int = 3) -> None:
    reqs = schedule_e1()
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda q: run_request(q, E1_ROLE), reqs))


def judge_e2() -> None:
    from football_review import judge
    from football_review.scoring import load_records

    keep = set(judge.human_sample("final"))
    man = judge._manifest()
    recs = [r for r in load_records("final") if r["request_id"] in keep and r["transport_status"] == "ok"]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda r: judge._judge_one(r, man, "final_retest"), recs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-e1", "run-e1", "judge-e2"])
    a = ap.parse_args()
    if a.cmd == "build-e1":
        print(len(build_e1()), "E1 manifest rows")
    elif a.cmd == "run-e1":
        run_e1()
    else:
        judge_e2()
