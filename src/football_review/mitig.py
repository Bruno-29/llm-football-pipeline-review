"""E9: can one prompt sentence stop invented bugs? (pre-registered; same E8 packets)

The review prompt gains one sentence (MITIGATION) and nothing else changes. Outcomes compared
with E8 for the same models: supported detection on defective modules and wrong-claim rate,
separately for defective and repaired modules.

    python -m football_review.mitig run <model_id> [--workers N]
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from football_review import runner

ROLE = "ext_buried_mitig"
MITIGATION = ("The code may be entirely correct. Report a problem only if you can point to the exact code "
              "that causes it and explain why it is wrong; otherwise report no issues.")
ANCHOR = "It is acceptable to report no problems."


def prompt(packet: str) -> str:
    base = (runner.PROMPTS / "review_prompt.md").read_text()
    assert ANCHOR in base
    return base.replace(ANCHOR, ANCHOR + " " + MITIGATION).replace("{{PACKET}}", packet)


def run(model: str, workers: int, repeats: int = 2) -> None:
    rows = [r for r in json.loads(runner.MANIFEST.read_text()) if r["role"] == "ext_buried"]
    reqs = [{"request_id": f"{r['packet_id']}__{model}__r{k}", "packet_id": r["packet_id"], "model_id": model,
             "repeat": k, "packet_sha256": r["packet_sha256"]} for r in rows for k in range(1, repeats + 1)]
    random.Random(99).shuffle(reqs)
    runner.user_prompt = prompt  # one process per model, so module state is safe
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda q: runner.run_request(q, ROLE), reqs))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("model")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.model, a.workers)
