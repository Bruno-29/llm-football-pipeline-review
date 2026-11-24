"""Build, verify and render all case pairs into neutral review packets.

Outputs:
  cases/packets/<packet_id>.md        what the reviewer sees (neutral id, no labels)
  cases/private/manifest.json         packet_id -> case, version, hash, expected answer
  cases/private/verification.json     executable verification results per case
"""

from __future__ import annotations

import hashlib
import json
import re

import pandas as pd

from football_review.contracts import VERSIONS, sha256_text, validate_study
from football_review.data import REPO_ROOT
from football_review.runtime import execute, prepare_run_dir
from football_review.specs import vaep, xg

ALL_SPECS = xg.SPECS + vaep.SPECS
PACKETS = REPO_ROOT / "cases" / "packets"
PRIVATE = REPO_ROOT / "cases" / "private"
PACKET_SALT = "llm-review-2026-11-24"


def packet_id(case_id: str, version: str) -> str:
    return "P-" + hashlib.sha256(f"{PACKET_SALT}|{case_id}|{version}".encode()).hexdigest()[:6]


def _extract(run_dir, name: str, n: int = 5) -> str:
    df = pd.read_parquet(run_dir / name)
    with pd.option_context("display.width", 250, "display.max_columns", 50,
                           "display.max_colwidth", 40):
        return df.head(n).to_string(index=False)


def render_packet(spec, version: str, run_dir, stdout: str) -> str:
    title = re.sub(r"\s*\(development\)", "", spec.title)
    parts = [
        "# Pipeline review packet", "",
        "## 1. Study summary", "",
        f"- **Title:** {title}",
        f"- **Purpose:** {spec.purpose}",
        f"- **Prediction time:** {spec.prediction_time}",
        f"- **Target:** {spec.target}",
        f"- **Evaluation claim:** {spec.evaluation_claim}", "",
        "## 2. Data", "",
    ]
    for name, desc in spec.data_files.items():
        parts.append(f"- `{name}`: {desc}")
    for name in spec.data_files:
        parts += ["", f"First rows of `{name}`:", "", "```text", _extract(run_dir, name), "```"]
    if spec.doc_excerpt:
        parts += ["", "## 3. Library documentation", "", "```text", spec.doc_excerpt, "```"]
    n = 4 if spec.doc_excerpt else 3
    parts += ["", f"## {n}. Code (`pipeline.py`)", "", "```python",
              (run_dir / "pipeline.py").read_text().rstrip(), "```", "",
              f"## {n + 1}. Run output (`python pipeline.py`)", "", "```text", stdout.rstrip(),
              "```", ""]
    return "\n".join(parts)


def build_all() -> dict:
    errors = validate_study(ALL_SPECS)
    if errors:
        raise SystemExit("study validation failed:\n" + "\n".join(errors))
    PACKETS.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    manifest, verification = [], {}
    for spec in ALL_SPECS:
        dirs, outs = {}, {}
        for v in VERSIONS:
            dirs[v] = prepare_run_dir(spec, v)
            outs[v] = execute(dirs[v])
        report = spec.verify(dirs)
        verification[spec.case_id] = report
        if not report["pass"]:
            print(f"EXCLUDED {spec.case_id}: verification failed {report}")
            continue
        for v in VERSIONS:
            text = render_packet(spec, v, dirs[v], outs[v])
            pid = packet_id(spec.case_id, v)
            (PACKETS / f"{pid}.md").write_text(text)
            manifest.append({
                "packet_id": pid, "case_id": spec.case_id, "version": v,
                "defect_type": spec.defect_type, "family": spec.family, "role": spec.role,
                "sample": spec.sample, "packet_sha256": sha256_text(text),
                "code_sha256": sha256_text(spec.render_code(v)),
                "chars": len(text),
                "expected_finding": spec.expected_finding if v == "defective" else
                "No targeted defect: the reviewer should NOT assert the targeted problem ("
                + spec.expected_finding + ")",
                "mechanism": spec.mechanism, "location": spec.location,
                "non_target_limitations": spec.non_target_limitations,
                "provenance": spec.provenance,
            })
        print(f"{spec.case_id}: verified, packets written")
    (PRIVATE / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (PRIVATE / "verification.json").write_text(json.dumps(verification, indent=2, default=str))
    return {"manifest": manifest, "verification": verification}


if __name__ == "__main__":
    build_all()
