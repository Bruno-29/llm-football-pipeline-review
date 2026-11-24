"""E5: can an LLM reproduce the findings of a published critical comparison of xT and VAEP?

Reference: Van Roy, Robberechts, Decroos, Davis (2020), "Valuing On-the-Ball Actions in Soccer:
A Critical Comparison of xT and VAEP" (AAAI 2020 workshop; tomdecroos.github.io/reports/xt_vs_vaep.pdf).
Reviewers see only the two METHOD sources: Karun Singh's xT blog post (text) and the anonymised
VAEP paper text used in E3. Method names are neutralised (xT -> ZT, VAEP -> AVF).

    python -m football_review.e5 build --xt-text <xt.txt>
    python -m football_review.e5 run [--local]
    python -m football_review.e5 judge [--model claude-fable-5-2]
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
from football_review.runner import MODELS, PACKETS, RAW, call_claude, parse_review

ROLE = "ext_comparison"
PACKET = PACKETS / "E5-two-methods.md"
PROMPT = REPO_ROOT / "prompts" / "e5_review_prompt.md"
JUDGE_PROMPT = REPO_ROOT / "prompts" / "e5_judge_prompt.md"
SEED = 20261124

# Findings of the critical comparison (reference list). Difficulty is our a-priori rating.
FINDINGS = {
    "C1": ("easy", "ZT/xT can only value actions that move the ball between zones (passes, dribbles, "
                   "crosses); defensive actions (tackles, interceptions) and within-zone actions such as "
                   "take-ons get zero value."),
    "C2": ("easy", "ZT/xT's game state is only the ball location: it ignores action context (type, "
                   "speed, preceding actions) and game context (score, time), which AVF/VAEP includes."),
    "C3": ("medium", "ZT/xT is possession-based and values only successful moves, so it ignores the risk "
                     "of conceding after a turnover and cannot distinguish better from worse failed actions "
                     "(e.g. a safe clearance out of play vs a giveaway); AVF/VAEP looks beyond turnovers "
                     "and models conceding."),
    "C4": ("medium", "ZT/xT's coarse grid gives (near) zero value to short moves that stay in one zone, "
                     "e.g. short dribbles inside the penalty box, although small location changes near "
                     "goal matter a lot."),
    "C5": ("easy", "AVF/VAEP is much less interpretable than ZT/xT (complex model vs one value per zone)."),
    "C6": ("hard", "AVF/VAEP player ratings are much less stable/robust across samples of matches than "
                   "ZT/xT ratings, because large values for goals make aggregate ratings depend on a few "
                   "(partly lucky) goals; ZT/xT's zonal values give consistent ratings."),
    "C7": ("medium", "Both methods favour attacking players: offensive actions can earn larger values, so "
                     "defenders are rated low."),
    "C8": ("hard", "AVF/VAEP rewards shooting and finishing (goals scored above shot quality) and "
                   "correlates more with goals; ZT/xT gives no credit for shots/goals and so favours "
                   "creative players (passes, dribbles into dangerous zones) and correlates more with "
                   "assists."),
    "C9": ("easy", "There is no ground truth for action values, so it is hard or impossible to decide "
                   "which method values actions correctly."),
}


def build_packet(xt_text: Path) -> str:
    xt = xt_text.read_text()
    xt = re.sub(r"(?m)^.*(@karun|karun\.in|karun\.singh|Karun Singh|pic\.twitter|— Last Row).*$\n?", "", xt)
    xt = re.sub(r"Expected Threat", "Zone Threat", xt, flags=re.I)
    xt = re.sub(r"\bxT\b", "ZT", xt)
    xt = re.sub(r"[ \t]+", " ", xt)
    vaep = (PACKETS / "E3-paper.md").read_text()
    vaep_body = vaep[vaep.index("```text") + 7: vaep.rindex("```")]
    return ("# Two methods for valuing on-the-ball actions in soccer\n\n"
            "Below are two source texts, extracted automatically from a blog post (Method ZT) and a "
            "research paper (Method AVF). Figures and interactive elements are missing. Author names "
            "are omitted.\n\n## Method ZT (blog post)\n\n```text\n" + xt.strip() +
            "\n```\n\n## Method AVF (research paper)\n\n```text\n" + vaep_body.strip() + "\n```\n")


def schedule(models: list[str]) -> list[dict]:
    h = sha256_text(PACKET.read_text())
    reqs = [{"request_id": f"E5-two-methods__{m}__r{k}", "packet_id": "E5-two-methods",
             "model_id": m, "repeat": k, "packet_sha256": h} for m in models for k in (1, 2, 3)]
    random.Random(SEED + 5).shuffle(reqs)
    return reqs


def run(models: list[str], workers: int) -> None:
    from football_review import runner

    orig = runner.user_prompt
    runner.user_prompt = lambda packet: PROMPT.read_text().replace("{{PACKET}}", packet)
    try:
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(lambda q: runner.run_request(q, ROLE), schedule(models)))
    finally:
        runner.user_prompt = orig


def judge(model: str = "claude-sonnet-5-5") -> None:
    ref = "\n".join(f"{k}: {v[1]}" for k, v in FINDINGS.items())
    out_dir = REPO_ROOT / "results" / "judge" / (ROLE if model == "claude-sonnet-5-5" else f"{ROLE}__{model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted((RAW / ROLE).glob("E5-two-methods__*.json")):
        rec = json.loads(p.read_text())
        out = out_dir / p.name
        if out.exists() or rec["transport_status"] != "ok":
            continue
        prompt = JUDGE_PROMPT.read_text().replace("{{REFERENCE}}", ref).replace(
            "{{RESPONSE}}", rec["raw_text"])
        res = call_claude({"model": model}, prompt)
        status, parsed = parse_review(res["text"])
        out.write_text(json.dumps({"request_id": rec["request_id"], "judge_model": model,
                                   "status": status, "labels": parsed, "raw": res["text"],
                                   "judge_prompt_sha256": sha256_text(JUDGE_PROMPT.read_text())},
                                  indent=2))
        print(rec["request_id"], status, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "judge"])
    ap.add_argument("--xt-text")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    a = ap.parse_args()
    if a.cmd == "build":
        PACKET.write_text(build_packet(Path(a.xt_text)))
        print(PACKET, len(PACKET.read_text()))
    elif a.cmd == "run":
        if a.local:
            for m in ("qwen3-14b", "gemma3-12b"):
                MODELS[m]["options"]["num_ctx"] = 32768
            run(["qwen3-14b", "gemma3-12b"], workers=1)
        else:
            run(["claude-opus-5-5", "claude-haiku-5-5"], workers=3)
    else:
        judge(a.model)
