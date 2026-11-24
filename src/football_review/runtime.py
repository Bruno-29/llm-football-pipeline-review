"""Render, execute and import case pipelines in isolated run directories."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import uuid
from pathlib import Path

from football_review.data import REPO_ROOT

CACHE = REPO_ROOT / "data" / "cache"
RUNS = REPO_ROOT / "results" / "case_runs"


def import_pipeline(path: Path):
    """Import a rendered pipeline.py under a unique module name (no shared state)."""
    name = f"pipeline_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare_run_dir(spec, version: str) -> Path:
    d = RUNS / spec.case_id / version
    d.mkdir(parents=True, exist_ok=True)
    cache = CACHE / spec.sample
    for name in spec.data_files:
        src = cache / name
        dst = d / name
        if src.exists() and not dst.exists():
            os.symlink(src, dst)
    if spec.arrange is not None:
        spec.arrange(d, cache)
    (d / "pipeline.py").write_text(spec.render_code(version))
    return d


def execute(run_dir: Path, timeout: int = 900) -> str:
    """Run pipeline.py in its directory; return stdout (stderr kept separately)."""
    proc = subprocess.run([sys.executable, "-W", "ignore", "pipeline.py"], cwd=run_dir,
                          capture_output=True, text=True, timeout=timeout)
    (run_dir / "stdout.txt").write_text(proc.stdout)
    (run_dir / "stderr.txt").write_text(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"{run_dir} failed:\n{proc.stderr[-3000:]}")
    return proc.stdout
