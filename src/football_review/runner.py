"""Independent review requests with raw-response persistence.

Each request = (packet, model, repeat) in a fresh session. Outputs are written to
results/raw/<role>/<request_id>.json and never overwritten once a response exists.
Retries happen only for transport failures (process error, timeout, HTTP error,
empty output) and every attempt is logged. Usage:

    python -m football_review.runner --role development --repeats 1
    python -m football_review.runner --role final --repeats 3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from football_review.contracts import sha256_text
from football_review.data import REPO_ROOT

PROMPTS = REPO_ROOT / "prompts"
PACKETS = REPO_ROOT / "cases" / "packets"
MANIFEST = REPO_ROOT / "cases" / "private" / "manifest.json"
RAW = REPO_ROOT / "results" / "raw"
NEUTRAL_CWD = Path.home() / ".cache" / "rvw"
SEED = 20261124
MAX_ATTEMPTS = 3

MODELS = {
    "claude-opus-5-5": {"route": "claude", "model": "claude-opus-5-5"},
    "claude-haiku-5-5": {"route": "claude", "model": "claude-haiku-5-5"},
    "qwen3-14b": {"route": "ollama", "model": "qwen3:14b", "think": True,
                  "options": {"temperature": 0.6, "top_p": 0.95, "top_k": 20,
                              "num_ctx": 16384, "num_predict": 8192}},
    "groq-gpt-oss-20b": {"route": "groq", "model": "openai/gpt-oss-20b",
                         "params": {"max_completion_tokens": 8192}},
    "groq-qwen3.8-27b": {"route": "groq", "model": "qwen/qwen3.8-27b",
                         "params": {"max_completion_tokens": 8192}},
    "groq-gpt-oss-120b": {"route": "groq", "model": "openai/gpt-oss-120b",
                          "params": {"max_completion_tokens": 8192}},
    "nvidia-gemma-4-31b": {"route": "openai", "model": "google/gemma-4-31b-it",
                           "url": "https://integrate.api.nvidia.com/v1/chat/completions",
                           "key_names": ["NVIDIA_API_KEY"], "params": {"max_tokens": 8192}},
    "nvidia-nemotron-3-ultra": {"route": "openai", "model": "nvidia/nemotron-3-ultra-550b-a55b",
                                "url": "https://integrate.api.nvidia.com/v1/chat/completions",
                                "key_names": ["NVIDIA_API_KEY_2"],
                                "params": {"max_tokens": 16384,
                                           "chat_template_kwargs": {"enable_thinking": True}}},
    "nvidia-kimi-k3.1-pro": {"route": "openai", "model": "moonshotai/kimi-k3.1-pro",
                             "url": "https://integrate.api.nvidia.com/v1/chat/completions",
                             "key_names": ["NVIDIA_API_KEY_3"],
                             "params": {"max_tokens": 16384, "reasoning_effort": "low"}},  # default effort hung >15 min
    "gemma3-12b": {"route": "ollama", "model": "gemma3:12b",
                   "options": {"temperature": 1.0, "top_p": 0.95, "top_k": 64,
                               "num_ctx": 16384, "num_predict": 4096}},
}


CORE_MODELS = ["claude-opus-5-5", "claude-haiku-5-5", "qwen3-14b", "gemma3-12b"]  # frozen core
GROQ_MODELS = ["groq-gpt-oss-20b", "groq-qwen3.8-27b", "groq-gpt-oss-120b"]
LOCAL_MODELS = ["qwen3-14b", "gemma3-12b"]  # stopped early (deviation 12): exploratory only
NVIDIA_MODELS = ["nvidia-gemma-4-31b", "nvidia-nemotron-3-ultra", "nvidia-kimi-k3.1-pro"]
ANALYSIS_MODELS = ["claude-opus-5-5", "claude-haiku-5-5"] + GROQ_MODELS + NVIDIA_MODELS


def system_prompt() -> str:
    return (PROMPTS / "system.txt").read_text().strip()


def user_prompt(packet_text: str) -> str:
    return (PROMPTS / "review_prompt.md").read_text().replace("{{PACKET}}", packet_text)


def prompt_hash() -> str:
    return sha256_text(system_prompt() + "\n---\n" + (PROMPTS / "review_prompt.md").read_text())


# ------------------------------------------------------------------ adapters
def call_claude(cfg: dict, prompt: str) -> dict:
    NEUTRAL_CWD.mkdir(parents=True, exist_ok=True)
    cmd = ["claude", "-p", "--safe-mode", "--model", cfg["model"], "--tools", "",
           "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
           "--system-prompt", system_prompt(), "--output-format", "json"]
    t0 = time.time()
    proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=900,
                          cwd=NEUTRAL_CWD)
    latency = time.time() - t0
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"claude exit {proc.returncode}: {proc.stderr[-500:]}")
    d = json.loads(proc.stdout)
    if d.get("is_error"):
        raise RuntimeError(f"claude is_error: {str(d.get('result'))[:500]}")
    usage = d.get("usage", {})
    return {"text": d.get("result", ""), "thinking": None, "latency_s": latency,
            "model_reported": list(d.get("modelUsage", {}).keys()),
            "input_tokens": usage.get("input_tokens", 0) + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens"),
            "stop_reason": d.get("stop_reason"),
            "list_price_equivalent_usd": d.get("total_cost_usd"),
            "provider_session_id": d.get("session_id")}


def call_ollama(cfg: dict, prompt: str) -> dict:
    body = {"model": cfg["model"], "stream": False, "keep_alive": "30m",
            "options": cfg["options"],
            "messages": [{"role": "system", "content": system_prompt()},
                         {"role": "user", "content": prompt}]}
    if "think" in cfg:
        body["think"] = cfg["think"]
    t0 = time.time()
    r = requests.post("http://localhost:11434/api/chat", json=body, timeout=2400)
    latency = time.time() - t0
    r.raise_for_status()
    d = r.json()
    msg = d.get("message", {})
    if not msg.get("content", "").strip():
        raise RuntimeError(f"empty content (done_reason={d.get('done_reason')})")
    return {"text": msg.get("content", ""), "thinking": msg.get("thinking"),
            "latency_s": latency, "model_reported": [d.get("model")],
            "input_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count"),
            "stop_reason": d.get("done_reason"), "list_price_equivalent_usd": 0.0,
            "provider_session_id": None}


def _env_key(*names: str) -> str:
    import os

    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    env = REPO_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() in names and value.strip():
                return value.strip().strip("'\"")
    raise RuntimeError(f"{names[0]} missing (set it in .env)")


def call_openai_compatible(cfg: dict, prompt: str) -> dict:
    """Generic OpenAI-compatible chat endpoint (used for NVIDIA build.nvidia.com)."""
    body = {"model": cfg["model"],
            "messages": [{"role": "system", "content": system_prompt()},
                         {"role": "user", "content": prompt}], **cfg.get("params", {})}
    headers = {"Authorization": f"Bearer {_env_key(*cfg['key_names'])}"}
    t0 = time.time()
    for _ in range(10):
        r = requests.post(cfg["url"], json=body, headers=headers, timeout=300)
        if r.status_code != 429:
            break
        try:
            wait = float(r.headers.get("retry-after", 20))
        except ValueError:
            wait = 20.0
        time.sleep(min(max(wait, 5.0), 90.0) + 2.0)
    r.raise_for_status()
    d = r.json()
    msg = d["choices"][0]["message"]
    if not (msg.get("content") or "").strip():
        raise RuntimeError(f"empty content (finish={d['choices'][0].get('finish_reason')})")
    u = d.get("usage") or {}
    return {"text": msg["content"], "thinking": msg.get("reasoning_content") or msg.get("reasoning"),
            "latency_s": time.time() - t0, "model_reported": [d.get("model")],
            "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"),
            "stop_reason": d["choices"][0].get("finish_reason"),
            "list_price_equivalent_usd": 0.0, "provider_session_id": d.get("id")}


def _groq_key() -> str:
    import os

    key = os.environ.get("GROQ_API_KEY")
    env = REPO_ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("GROQ_API_KEY", "API_GROQ_KEY") and value.strip():
                key = value.strip().strip("'\"")
    if not key:
        raise RuntimeError("GROQ_API_KEY missing (set it in .env)")
    return key


def call_groq(cfg: dict, prompt: str) -> dict:
    """OpenAI-compatible Groq chat completions; provider-default sampling unless configured."""
    body = {"model": cfg["model"],
            "messages": [{"role": "system", "content": system_prompt()},
                         {"role": "user", "content": prompt}],
            **cfg.get("params", {})}
    headers = {"Authorization": f"Bearer {_groq_key()}"}
    t0 = time.time()
    for _ in range(10):  # per-minute token limit: wait as instructed, counts as transport
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=body,
                          headers=headers, timeout=600)
        if r.status_code != 429:
            break
        try:
            wait = float(r.headers.get("retry-after", 30))
        except ValueError:
            wait = 30.0
        time.sleep(min(max(wait, 5.0), 90.0) + 2.0)
    if r.status_code == 413:
        raise RuntimeError(f"413 request exceeds free-tier tokens-per-minute: {r.text[:200]}")
    r.raise_for_status()
    d = r.json()
    msg = d["choices"][0]["message"]
    if not (msg.get("content") or "").strip():
        raise RuntimeError(f"empty content (finish={d['choices'][0].get('finish_reason')})")
    u = d.get("usage", {})
    return {"text": msg["content"], "thinking": msg.get("reasoning"), "latency_s": time.time() - t0,
            "model_reported": [d.get("model")], "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
            "stop_reason": d["choices"][0].get("finish_reason"),
            "list_price_equivalent_usd": 0.0, "provider_session_id": d.get("id")}


ADAPTERS = {"claude": call_claude, "ollama": call_ollama, "groq": call_groq,
            "openai": call_openai_compatible}


# ------------------------------------------------------------------ parsing
def parse_review(text: str) -> tuple[str, dict | None]:
    """Lenient JSON extraction; the raw text is always kept unchanged."""
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    inner = t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""
    fixed = re.sub(r",\s*([}\]])", r"\1", inner.replace("\\'", "'"))
    for candidate in (t, inner, fixed):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return ("ok" if candidate == t else "ok_extracted"), obj
        except json.JSONDecodeError:
            pass
    return "malformed", None


# ------------------------------------------------------------------ scheduling
def build_schedule(role: str, repeats: int, models: list[str]) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    reqs = []
    for row in manifest:
        if row["role"] != role:
            continue
        for m in models:
            for rep in range(1, repeats + 1):
                reqs.append({"request_id": f"{row['packet_id']}__{m}__r{rep}",
                             "packet_id": row["packet_id"], "model_id": m, "repeat": rep,
                             "packet_sha256": row["packet_sha256"]})
    random.Random(SEED).shuffle(reqs)
    for i, r in enumerate(reqs):
        r["schedule_position"] = i
    return reqs


_lock = threading.Lock()


def run_request(req: dict, role: str) -> dict:
    out_path = RAW / role / f"{req['request_id']}.json"
    if out_path.exists():
        rec = json.loads(out_path.read_text())
        if rec["transport_status"] == "ok":
            return rec
    packet = (PACKETS / f"{req['packet_id']}.md").read_text()
    if sha256_text(packet) != req["packet_sha256"]:
        raise RuntimeError(f"packet hash mismatch for {req['packet_id']}")
    cfg = MODELS[req["model_id"]]
    prompt = user_prompt(packet)
    attempts = []
    result = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        try:
            result = ADAPTERS[cfg["route"]](cfg, prompt)
            attempts.append({"attempt": attempt, "started_utc": started, "status": "ok"})
            break
        except Exception as e:  # transport failure only
            attempts.append({"attempt": attempt, "started_utc": started,
                             "status": "transport_error", "error": str(e)[:1000]})
            time.sleep(5 * attempt)
    rec = {**req, "role": role, "prompt_sha256": prompt_hash(),
           "request_sha256": sha256_text(prompt),
           "model_config": {k: v for k, v in cfg.items()}, "attempts": attempts,
           "transport_status": "ok" if result else "failed",
           "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if result:
        status, parsed = parse_review(result["text"])
        rec.update({"raw_text": result["text"], "raw_thinking": result["thinking"],
                    "response_sha256": sha256_text(result["text"]), "parse_status": status,
                    "parsed": parsed, **{k: v for k, v in result.items()
                                         if k not in ("text", "thinking")}})
    with _lock:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rec, indent=2))
        print(f"[{rec['completed_utc']}] {req['request_id']} {rec['transport_status']} "
              f"{rec.get('parse_status', '-')} {rec.get('latency_s', 0):.0f}s", flush=True)
    return rec


def run(role: str, repeats: int, models: list[str], claude_workers: int = 3) -> None:
    sched = build_schedule(role, repeats, models)
    (RAW / role).mkdir(parents=True, exist_ok=True)
    name = "_schedule.json" if sorted(models) == sorted(CORE_MODELS) else \
        "_schedule_" + "_".join(sorted(models)) + ".json"
    (RAW / role / name).write_text(json.dumps(sched, indent=2))
    claude_q = [r for r in sched if MODELS[r["model_id"]]["route"] == "claude"]
    local_q = [r for r in sched if MODELS[r["model_id"]]["route"] == "ollama"]
    groq_q = [r for r in sched if MODELS[r["model_id"]]["route"] in ("groq", "openai")]

    def local_lane():
        for r in local_q:  # one local model call at a time (single GPU)
            run_request(r, role)

    t = threading.Thread(target=local_lane)
    t.start()
    with ThreadPoolExecutor(max_workers=claude_workers + 3) as ex:
        list(ex.map(lambda r: run_request(r, role), claude_q + groq_q))
    t.join()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["development", "final"], required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--models", nargs="*", default=CORE_MODELS)
    args = ap.parse_args()
    run(args.role, args.repeats, args.models)
