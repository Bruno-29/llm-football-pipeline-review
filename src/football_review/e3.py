"""E3: recovery of author-stated limitations of the VAEP paper (pre-registered extension).

The reviewer sees the paper text (arXiv 1802.07127v2) with Section 5.7 "Discussion of remaining
challenges", the acknowledgements and the reference list removed, and with title, authors,
affiliations, URLs and the method names (VAEP, SPADL) neutralised. The judge scores which
author-stated limitations each review recovers.

    python -m football_review.e3 build --pdf <path>   # writes cases/packets/E3-paper.md
    python -m football_review.e3 run                  # Claude now; --local for Ollama models
    python -m football_review.e3 judge
"""

from __future__ import annotations

import argparse
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from football_review.contracts import sha256_text
from football_review.data import REPO_ROOT
from football_review.runner import (ADAPTERS, MODELS, PACKETS, RAW, call_claude, parse_review,
                                    system_prompt)

ROLE = "ext_limitations"
PACKET = PACKETS / "E3-paper.md"
PROMPT = REPO_ROOT / "prompts" / "e3_review_prompt.md"
JUDGE_PROMPT = REPO_ROOT / "prompts" / "e3_judge_prompt.md"
JUDGE_DIR = REPO_ROOT / "results" / "judge" / ROLE
SEED = 20261124

# Author-stated limitations (reference list). Hidden = removed from the packet (primary score).
LIMITATIONS = {
    "L1": ("hidden", "Only on-the-ball actions are valued; off-the-ball defending (positioning, "
                     "anticipation, preventing possession) is not valued."),
    "L2": ("hidden", "Players are hard to compare across leagues: valuable actions are easier "
                     "to perform in weaker/minor leagues than in stronger leagues."),
    "L3": ("hidden", "Players are hard to compare across clubs in the same league: valuable "
                     "actions are easier in a top club with strong teammates."),
    "L4": ("hidden", "Practical adoption/trust: ratings are less intuitive than traditional "
                     "metrics, so scouts may not trust or understand them."),
    "L5": ("visible", "No ground truth exists for action values or player ratings; only the "
                      "underlying scoring/conceding probability models can be evaluated."),
    "L6": ("visible", "Only event stream data is used, not optical tracking data."),
    "L7": ("visible", "The game state is approximated by the previous three actions, which loses "
                      "information."),
}


def build_packet(pdf: Path) -> str:
    import pypdf

    text = "\n".join(p.extract_text() for p in pypdf.PdfReader(str(pdf)).pages)
    lines = text.splitlines()

    def find(pattern: str, start: int = 0) -> int:
        return next(i for i in range(start, len(lines)) if re.match(pattern, lines[i]))

    a0, k0 = find(r"^ABSTRACT"), find(r"^ACM Reference Format")
    intro = find(r"^1 INTRODUCTION")
    s57, rw = find(r"^5\.7 Discussion"), find(r"^6 RELATED WORK")
    ack, app = find(r"^8 ACKNOWLEDGMENTS"), find(r"^A APPENDIX")
    keep = lines[a0:k0] + lines[intro:s57] + lines[rw:ack] + lines[app:]
    body = "\n".join(l for l in keep if not re.search(r"https?://|arXiv:|^\d+https?", l))
    for old, new in [("VAEP", "AVF"), ("SPADL", "ADL"), ("Soccer Player Action Description "
                                                         "Language", "Action Description Language"),
                     ("Valuing Actions by Estimating Probabilities", "Action Value Framework")]:
        body = body.replace(old, new)
    body = re.sub(r"vaep", "avf", body, flags=re.I)
    body = body.replace("Decroos et al. [10]", "Prior work [10]")
    body = re.sub(r"\(S\s*occer\s*P\s*layer\s*A\s*ction\s*D\s*escription\s*L\s*anguage\)", "", body)
    header = ("# Research paper for review\n\nThe text below was extracted automatically from a "
              "PDF, so line breaks and tables may be imperfect. Figures are not included. "
              "Authors, title and references are omitted.\n\n```text\n")
    return header + body + "\n```\n"


def review_prompt(packet: str) -> str:
    return PROMPT.read_text().replace("{{PACKET}}", packet)


def schedule(models: list[str]) -> list[dict]:
    h = sha256_text(PACKET.read_text())
    reqs = [{"request_id": f"E3-paper__{m}__r{k}", "packet_id": "E3-paper", "model_id": m,
             "repeat": k, "packet_sha256": h} for m in models for k in (1, 2, 3)]
    random.Random(SEED + 3).shuffle(reqs)
    return reqs


def run(models: list[str], workers: int) -> None:
    from football_review import runner

    orig = runner.user_prompt
    runner.user_prompt = review_prompt  # same runner, E3 prompt
    try:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda q: runner.run_request(q, ROLE), schedule(models)))
    finally:
        runner.user_prompt = orig


def judge() -> None:
    ref = "\n".join(f"{k}: {v[1]}" for k, v in LIMITATIONS.items())
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    for rec_path in sorted((RAW / ROLE).glob("E3-paper__*.json")):
        rec = json.loads(rec_path.read_text())
        out = JUDGE_DIR / rec_path.name
        if out.exists() or rec["transport_status"] != "ok":
            continue
        prompt = JUDGE_PROMPT.read_text().replace("{{REFERENCE}}", ref).replace(
            "{{RESPONSE}}", rec["raw_text"])
        res = call_claude({"model": "claude-sonnet-5-5"}, prompt)
        status, parsed = parse_review(res["text"])
        out.write_text(json.dumps({"request_id": rec["request_id"], "status": status,
                                   "labels": parsed, "raw": res["text"],
                                   "judge_prompt_sha256": sha256_text(JUDGE_PROMPT.read_text())},
                                  indent=2))
        print(rec["request_id"], status, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "judge"])
    ap.add_argument("--pdf")
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        PACKET.write_text(build_packet(Path(a.pdf)))
        print(PACKET, len(PACKET.read_text()))
    elif a.cmd == "run":
        if a.local:
            for m in ("qwen3-14b", "gemma3-12b"):
                MODELS[m]["options"]["num_ctx"] = 32768  # paper is ~11k tokens
            run(["qwen3-14b", "gemma3-12b"], workers=1)
        else:
            run(["claude-opus-5-5", "claude-haiku-5-5"], workers=3)
    else:
        judge()
