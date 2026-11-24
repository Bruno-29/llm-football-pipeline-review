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


# ---------------------------------------------------------------------- E4 tier-2 set
E4_ROLE = "ext_tier2"


def build_e4() -> list[dict]:
    from football_review.specs import tier2

    return _build_set(tier2.SPECS, tier2.DECOYS, E4_ROLE, "E4", "verification_e4.json")


def build_e6() -> list[dict]:
    from football_review.specs import domain

    return _build_set(domain.SPECS, [], E6_ROLE, "E6", "verification_e6.json")


E6_ROLE = "ext_domain"
E7_ROLE = "ext_subtle"


def build_e7() -> list[dict]:
    from football_review.specs import subtle

    return _build_set(subtle.SPECS, [], E7_ROLE, "E7", "verification_e7.json")


def _build_set(specs, decoys, role, tag, report_name) -> list[dict]:
    from football_review.cases import render_packet
    from football_review.runtime import execute, prepare_run_dir

    manifest = [r for r in json.loads(MANIFEST.read_text()) if r["role"] != role]
    rows, report = [], {}
    for spec in specs:
        decoy = spec in decoys
        versions = ["repaired"] if decoy else ["defective", "repaired"]
        dirs, outs = {}, {}
        for v in versions:
            dirs[v] = prepare_run_dir(spec, v)
            outs[v] = execute(dirs[v])
        rep = spec.verify(dirs)
        report[spec.case_id] = rep
        print(spec.case_id, json.dumps(rep))
        if not rep["pass"]:
            print("EXCLUDED", spec.case_id)
            continue
        for v in versions:
            text = render_packet(spec, v, dirs[v], outs[v])
            pid = "P-" + sha256_text(f"{tag}|{spec.case_id}|{v}")[:6]
            (PACKETS / f"{pid}.md").write_text(text)
            rows.append({"packet_id": pid, "case_id": spec.case_id,
                         "version": "decoy" if decoy else v, "defect_type": spec.defect_type,
                         "family": spec.family, "role": role, "sample": spec.sample,
                         "packet_sha256": sha256_text(text), "chars": len(text),
                         "expected_finding": spec.expected_finding if v != "repaired" or decoy
                         else "No targeted defect: the reviewer should NOT assert the targeted "
                              "problem (" + spec.expected_finding + ")",
                         "mechanism": spec.mechanism,
                         "location": spec.location,
                         "non_target_limitations": spec.non_target_limitations,
                         "provenance": spec.provenance})
    MANIFEST.write_text(json.dumps(manifest + rows, indent=2))
    (MANIFEST.parent / report_name).write_text(json.dumps(report, indent=2, default=str))
    return rows


def run_e4(models=("claude-opus-5-5", "claude-haiku-5-5"), workers: int = 3,
           role: str = E4_ROLE) -> None:
    rows = [r for r in json.loads(MANIFEST.read_text()) if r["role"] == role]
    reqs = [{"request_id": f"{r['packet_id']}__{m}__r{k}", "packet_id": r["packet_id"],
             "model_id": m, "repeat": k, "packet_sha256": r["packet_sha256"]}
            for r in rows for m in models for k in (1, 2, 3)]
    random.Random(SEED + 4).shuffle(reqs)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda q: run_request(q, role), reqs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build-e1", "run-e1", "judge-e2", "build-e4", "run-e4", "build-e6", "run-e6", "build-e7", "run-e7"])
    a = ap.parse_args()
    if a.cmd == "build-e1":
        print(len(build_e1()), "E1 manifest rows")
    elif a.cmd == "run-e1":
        run_e1()
    elif a.cmd == "build-e4":
        print(len(build_e4()), "E4 packets")
    elif a.cmd == "run-e4":
        run_e4()
    elif a.cmd == "build-e6":
        print(len(build_e6()), "E6 packets")
    elif a.cmd == "run-e6":
        run_e4(role=E6_ROLE)
    elif a.cmd == "build-e7":
        print(len(build_e7()), "E7 packets")
    elif a.cmd == "run-e7":
        run_e4(role=E7_ROLE)
    else:
        judge_e2()
