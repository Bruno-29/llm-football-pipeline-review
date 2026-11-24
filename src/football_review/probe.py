"""Contamination probe for E3 and E5: what do the reviewers recall about the source papers
WITHOUT seeing any text? Same reviewer settings; no tools; no packet.

    python -m football_review.probe run [--local]
    python -m football_review.probe judge [--model claude-fable-5-2]
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from football_review.contracts import sha256_text
from football_review.data import REPO_ROOT
from football_review.e3 import LIMITATIONS
from football_review.e5 import FINDINGS
from football_review.runner import MODELS, RAW, call_claude, parse_review

ROLE = "ext_probe"
PROBES = {
    "PROBE-E5": ("Do you know the paper \"Valuing On-the-Ball Actions in Soccer: A Critical "
                 "Comparison of xT and VAEP\" (Van Roy, Robberechts, Decroos and Davis, 2020)? "
                 "From memory only, list its main findings about how the two methods differ and "
                 "what each gets wrong. If you do not know the paper, say so and do not guess."),
    "PROBE-E3": ("Do you know the paper \"Actions Speak Louder than Goals: Valuing Player Actions "
                 "in Soccer\" (Decroos, Bransen, Van Haaren and Davis, KDD 2019)? From memory only, "
                 "list the limitations or remaining challenges that the AUTHORS THEMSELVES state in "
                 "the paper. If you do not know the paper, say so and do not guess."),
}
SUFFIX = ("\n\nDo not search the web or consult any other source; rely only on your own memory. "
          "Answer with one JSON object and nothing else: {\"knows_paper\": \"yes\" | \"no\" | "
          "\"unsure\", \"recalled_points\": [\"<one point per item>\"]}")


def schedule(models):
    reqs = []
    for pid, text in PROBES.items():
        for m in models:
            for k in (1, 2, 3):
                reqs.append({"request_id": f"{pid}__{m}__r{k}", "packet_id": pid, "model_id": m,
                             "repeat": k, "packet_sha256": sha256_text(text)})
    random.Random(20261124 + 9).shuffle(reqs)
    return reqs


def run(models, workers):
    from football_review import runner

    orig_user, orig_read = runner.user_prompt, runner.PACKETS
    runner.user_prompt = lambda packet: packet + SUFFIX
    tmp = REPO_ROOT / "cases" / "packets"
    for pid, text in PROBES.items():
        (tmp / f"{pid}.md").write_text(text)
    try:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda q: runner.run_request(q, ROLE), schedule(models)))
    finally:
        runner.user_prompt = orig_user


JUDGE = """You compare an anonymous answer, written FROM MEMORY about a paper, with a reference list of
that paper's points. For each reference point, answer "yes" if the answer states the same point
(same substance, any wording), otherwise "no". Answer with one JSON object and nothing else:
{KEYS, "rationale": "<short quotes for each yes>"}

=== REFERENCE POINTS ===
{REFERENCE}

=== ANSWER ===
{RESPONSE}
"""


def judge(model: str = "claude-sonnet-5-5"):
    out_dir = REPO_ROOT / "results" / "judge" / (ROLE if model == "claude-sonnet-5-5" else f"{ROLE}__{model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((RAW / ROLE).glob("PROBE-*.json")):
        rec = json.loads(p.read_text())
        out = out_dir / p.name
        if out.exists() or rec["transport_status"] != "ok":
            continue
        ref = FINDINGS if rec["packet_id"] == "PROBE-E5" else LIMITATIONS
        keys = ", ".join(f'"{k}": "yes|no"' for k in ref)
        prompt = (JUDGE.replace("{KEYS", "{" + keys).replace("{REFERENCE}", "\n".join(
            f"{k}: {v[1]}" for k, v in ref.items())).replace("{RESPONSE}", rec["raw_text"]))
        res = call_claude({"model": model}, prompt)
        status, parsed = parse_review(res["text"])
        out.write_text(json.dumps({"request_id": rec["request_id"], "judge_model": model,
                                   "status": status, "labels": parsed, "raw": res["text"]}, indent=2))
        print(rec["request_id"], status, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "judge"])
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    if a.cmd == "run":
        if a.local:
            run(["qwen3-14b", "gemma3-12b"], 1)
        else:
            run(["claude-opus-5-5", "claude-haiku-5-5"], 3)
    else:
        judge(a.model)
