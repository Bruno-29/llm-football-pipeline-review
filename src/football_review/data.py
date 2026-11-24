"""StatsBomb Open Data acquisition, provenance and SPADL conversion.

Files are fetched from a pinned commit of https://github.com/hudl/open-data
into data/raw/statsbomb/ (git-ignored; never redistributed). Every fetched
file gets a SHA-256 entry in data/manifests/statsbomb_files.csv.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
OPEN_DATA_COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
RAW_BASE = f"https://raw.githubusercontent.com/hudl/open-data/{OPEN_DATA_COMMIT}/data"
RAW_DIR = REPO_ROOT / "data" / "raw" / "statsbomb" / "data"
FILE_MANIFEST = REPO_ROOT / "data" / "manifests" / "statsbomb_files.csv"


@dataclass(frozen=True)
class Sample:
    """One competition-season used by the study."""

    name: str
    competition_id: int
    season_id: int
    role: str  # "final" or "development"
    max_matches: int | None = None


SAMPLES = [
    Sample("bundesliga_2015_16", 9, 27, "final"),
    Sample("world_cup_2022", 43, 106, "final"),
    Sample("euro_2024", 55, 282, "final"),
    Sample("womens_euro_2025_dev", 53, 315, "development", max_matches=6),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _record(rel: str, path: Path) -> None:
    FILE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    existing = set()
    if FILE_MANIFEST.exists():
        with FILE_MANIFEST.open() as f:
            existing = {row["path"] for row in csv.DictReader(f)}
    if rel in existing:
        return
    new = not FILE_MANIFEST.exists()
    with FILE_MANIFEST.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["path", "sha256", "bytes", "commit", "retrieved_utc"])
        w.writerow([rel, _sha256(path), path.stat().st_size, OPEN_DATA_COMMIT,
                    dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")])


def fetch(rel: str, session: requests.Session | None = None) -> Path:
    """Fetch data/<rel> from the pinned commit unless cached; return local path."""
    path = RAW_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        s = session or requests.Session()
        r = s.get(f"{RAW_BASE}/{rel}", timeout=120)
        r.raise_for_status()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.rename(path)
    _record(rel, path)
    return path


def sample_matches(sample: Sample) -> pd.DataFrame:
    fetch("competitions.json")
    p = fetch(f"matches/{sample.competition_id}/{sample.season_id}.json")
    m = pd.json_normalize(json.loads(p.read_text()))
    m = m.sort_values(["match_date", "kick_off", "match_id"]).reset_index(drop=True)
    if sample.max_matches is not None:
        m = m.head(sample.max_matches)
    return m


def download_sample(sample: Sample) -> list[int]:
    s = requests.Session()
    ids = sample_matches(sample)["match_id"].astype(int).tolist()
    for mid in ids:
        fetch(f"events/{mid}.json", s)
    return ids


def loader():
    from socceraction.data.statsbomb import StatsBombLoader

    return StatsBombLoader(getter="local", root=str(RAW_DIR))


def load_events(match_id: int) -> pd.DataFrame:
    """Raw StatsBomb events (socceraction loader schema), in provider order."""
    fetch(f"events/{match_id}.json")
    return loader().events(match_id, load_360=False)


def load_actions(match_id: int, home_team_id: int) -> pd.DataFrame:
    """SPADL actions for one match with stable ids preserved.

    Keeps original_event_id so every action can be traced to the provider event.
    """
    from socceraction.spadl import add_names
    from socceraction.spadl.statsbomb import convert_to_actions

    events = load_events(match_id)
    actions = convert_to_actions(events, home_team_id)
    actions = add_names(actions)
    actions["action_index"] = range(len(actions))
    return actions


if __name__ == "__main__":
    for smp in SAMPLES:
        got = download_sample(smp)
        print(f"{smp.name}: {len(got)} matches")
