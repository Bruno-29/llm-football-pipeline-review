"""Run every set for ONE model with its own worker pool, in priority order (resumable).

    python -m football_review.run_model <model_id> [--workers 6] [--sets core e8 short e6 e7 e4 probe e3e5]
"""

from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from football_review import runner


def _pool(reqs, role, workers):
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda q: runner.run_request(q, role), reqs))


def core(m, w):
    _pool([r for r in runner.build_schedule("final", 3, [m])], "final", w)


def manifest_role(m, role, w, repeats=3):
    rows = [r for r in json.loads(runner.MANIFEST.read_text()) if r["role"] == role]
    reqs = [{"request_id": f"{r['packet_id']}__{m}__r{k}", "packet_id": r["packet_id"], "model_id": m,
             "repeat": k, "packet_sha256": r["packet_sha256"]} for r in rows for k in range(1, repeats + 1)]
    random.Random(7).shuffle(reqs)
    _pool(reqs, role, w)


def short(m, w):
    from football_review import shortcrit
    shortcrit.run([m])


def probe(m, w):
    from football_review import probe as P
    P.run([m], 1)


def e3e5(m, w):
    from football_review import e3, e5
    e3.run([m], 1)
    e5.run([m], 1)


SETS = {"core": core, "e8": lambda m, w: manifest_role(m, "ext_buried", w, 2),
        "short": short, "e6": lambda m, w: manifest_role(m, "ext_domain", w),
        "e7": lambda m, w: manifest_role(m, "ext_subtle", w),
        "e4": lambda m, w: manifest_role(m, "ext_tier2", w), "probe": probe, "e3e5": e3e5}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sets", nargs="*", default=list(SETS))
    a = ap.parse_args()
    for s in a.sets:
        print("=== set", s, flush=True)
        SETS[s](a.model, a.workers)
    print("MODEL-DONE", a.model, flush=True)
