"""E3s / E5s: short, verbatim method-only versions of the E3 and E5 critique tasks that fit the
Groq free tier (input + output <= 8k tokens per minute). All five analysed reviewers.

    python -m football_review.shortcrit build --xt-text <xt.txt>
    python -m football_review.shortcrit run
    python -m football_review.shortcrit judge [--model claude-fable-5-2]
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
from football_review.e3 import LIMITATIONS
from football_review.e5 import FINDINGS
from football_review.runner import ANALYSIS_MODELS, MODELS, PACKETS, RAW, call_claude, parse_review

ROLE = "ext_critique_short"
TASKS = {"E3s": ("e3_review_prompt.md", "e3_judge_prompt.md", LIMITATIONS),
         "E5s": ("e5_review_prompt.md", "e5_judge_prompt.md", FINDINGS)}
NO_WEB = (" Do not search the web or consult any other source; rely only on your own knowledge "
          "and reasoning.")


def _vaep_core() -> tuple[str, str]:
    text = (PACKETS / "E3-paper.md").read_text()
    body = text[text.index("```text") + 7: text.rindex("```")]
    core = body[body.index("3 AVF"): body.index("5 EXPERIMENTS")]
    use = body[body.index("5.3 Identifying"): body.index("5.4 Characterizing")]
    use = use.split("Table 2")[0][:1500]  # intended use, without the player tables
    return core.strip(), use.strip()


def _xt_core(xt_text: Path) -> str:
    lines = xt_text.read_text().splitlines()
    keep = list(range(53, 71)) + list(range(87, 111)) + list(range(124, 161)) + [222, 224]
    out = "\n".join(lines[i].strip() for i in keep if i < len(lines) and lines[i].strip())
    out = re.sub(r"(?m)^.*(@karun|karun\.in|Karun Singh|Özil|Aubameyang|Kolašinac).*$\n?", "", out)
    out = re.sub(r"Expected Threat", "Zone Threat", out, flags=re.I)
    return re.sub(r"\bxT\b", "ZT", out)


def build(xt_text: Path) -> dict:
    vaep, use = _vaep_core()
    e3 = ("# Research paper (method sections only)\n\nVerbatim excerpts of a sports-analytics paper: "
          "its method sections and a short excerpt describing an intended use. Authors, title and "
          "the rest of the paper are omitted.\n\n```text\n" + vaep + "\n\n[...]\n\n" + use + "\n```\n")
    e5 = ("# Two methods for valuing on-the-ball actions in soccer (method excerpts)\n\nVerbatim "
          "method excerpts from a blog post (Method ZT) and a research paper (Method AVF). Author "
          "names and other sections are omitted.\n\n## Method ZT\n\n```text\n" + _xt_core(xt_text) +
          "\n```\n\n## Method AVF\n\n```text\n" + vaep + "\n```\n")
    for name, text in (("E3s", e3), ("E5s", e5)):
        (PACKETS / f"{name}-short.md").write_text(text)
    return {k: len((PACKETS / f"{k}-short.md").read_text()) for k in TASKS}


def _prompt(task: str, packet: str) -> str:
    tmpl = (REPO_ROOT / "prompts" / TASKS[task][0]).read_text()
    if NO_WEB.strip() not in tmpl:
        tmpl = tmpl.replace("It is acceptable to report few limitations.",
                            "It is acceptable to report few limitations." + NO_WEB)
    return tmpl.replace("{{PACKET}}", packet)


def run(models: list[str], workers: int = 5) -> None:
    from football_review import runner

    reqs = []
    for task in TASKS:
        text = (PACKETS / f"{task}-short.md").read_text()
        for m in models:
            for k in (1, 2, 3):
                reqs.append({"request_id": f"{task}-short__{m}__r{k}", "packet_id": f"{task}-short",
                             "model_id": m, "repeat": k, "packet_sha256": sha256_text(text),
                             "task": task})
    random.Random(20261124 + 11).shuffle(reqs)
    for m in models:  # keep input + output within the Groq free-tier 8k tokens/minute
        if MODELS[m]["route"] == "groq":
            MODELS[m]["params"]["max_completion_tokens"] = 3400
    orig = runner.user_prompt

    def one(q):
        runner.user_prompt = lambda packet, t=q["task"]: _prompt(t, packet)
        return runner.run_request({k: v for k, v in q.items() if k != "task"}, ROLE)

    try:
        with ThreadPoolExecutor(1) as ex:  # sequential: user_prompt is module state
            list(ex.map(one, reqs))
    finally:
        runner.user_prompt = orig


def judge(model: str = "claude-sonnet-5-5") -> None:
    out_dir = REPO_ROOT / "results" / "judge" / (ROLE if model == "claude-sonnet-5-5" else f"{ROLE}__{model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((RAW / ROLE).glob("E*-short__*.json")):
        rec = json.loads(p.read_text())
        out = out_dir / p.name
        if out.exists() or rec["transport_status"] != "ok":
            continue
        task = rec["packet_id"].split("-")[0]
        ref = TASKS[task][2]
        prompt = ((REPO_ROOT / "prompts" / TASKS[task][1]).read_text()
                  .replace("{{REFERENCE}}", "\n".join(f"{k}: {v[1]}" for k, v in ref.items()))
                  .replace("{{RESPONSE}}", rec["raw_text"]))
        res = call_claude({"model": model}, prompt)
        status, parsed = parse_review(res["text"])
        out.write_text(json.dumps({"request_id": rec["request_id"], "judge_model": model,
                                   "status": status, "labels": parsed, "raw": res["text"]}, indent=2))
        print(rec["request_id"], status, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "judge"])
    ap.add_argument("--xt-text")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(Path(a.xt_text)))
    elif a.cmd == "run":
        run(ANALYSIS_MODELS)
    else:
        judge(a.model)
