"""Capability profile: models (weak -> strong) x categories, from saved judge labels.

    python -m football_review.profile [--judge sonnet|fable]
Writes results/poster/profile.json and results/poster/fig_profile.svg.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from football_review.poster_data import LABEL, OUT, _judge_dir_labels, load, save  # noqa: E402

MODELS = ["groq-gpt-oss-20b", "groq-qwen3.8-27b", "nvidia-gemma-4-31b", "groq-gpt-oss-120b",
          "nvidia-nemotron-3-ultra", "nvidia-kimi-k3.1-pro", "claude-haiku-5-5", "claude-opus-5-5"]
CATS = [("WITH TELLS", "Code bugs", ""), ("WITH TELLS", "Football semantics", ""),
        ("WITH TELLS", "Decoys", ""),
        ("REALISTIC", "Buried detection", ""), ("REALISTIC", "No false accusations", ""),
        ("CRITIQUE", "Paper limitations", ""), ("CRITIQUE", "Critical insight", "")]
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "svg.fonttype": "none", "pdf.fonttype": 42})


def _ba(df):
    d, r = df[df.version == "defective"], df[df.version == "repaired"]
    if d.empty or r.empty:
        return np.nan, 0
    return 0.5 * (d.supported_detection.mean() + (~r.asserted).mean()), len(d) + len(r)


def _short(role_dir_suffix: str, task: str, keys: list[str]) -> pd.DataFrame:
    lab = _judge_dir_labels("ext_critique_short", role_dir_suffix)
    if lab.empty:
        return lab
    lab = lab[lab.index.isin(lab.index)]
    return lab


def compute(judge: str = "fable") -> dict:
    sets = {r: load(r, judge) for r in ["final", "ext_tier2", "ext_subtle", "ext_domain", "ext_buried"]}
    code = pd.concat([d[d.version.isin(["defective", "repaired"])] for k, d in sets.items()
                      if d is not None and k in ("final", "ext_tier2", "ext_subtle")])
    e6, e8 = sets["ext_domain"], sets["ext_buried"]
    decoys = sets["ext_tier2"][sets["ext_tier2"].version == "decoy"] if sets["ext_tier2"] is not None else None
    suffix = "" if judge == "sonnet" else "__claude-fable-5-2"
    short = _judge_dir_labels("ext_critique_short", suffix)
    out = {}
    for m in MODELS:
        row = {"Code bugs": _ba(code[code.model_id == m]),
               "Football semantics": _ba(e6[e6.model_id == m]) if e6 is not None else (np.nan, 0)}
        g = decoys[decoys.model_id == m] if decoys is not None else pd.DataFrame()
        row["Decoys"] = ((~g.asserted).mean(), len(g)) if len(g) else (np.nan, 0)
        g = e8[(e8.model_id == m) & (e8.version == "defective")] if e8 is not None else pd.DataFrame()
        row["Buried detection"] = (g.supported_detection.mean(), len(g)) if len(g) else (np.nan, 0)
        g = e8[e8.model_id == m] if e8 is not None else pd.DataFrame()
        row["No false accusations"] = ((~g.has_invalid).mean(), len(g)) if len(g) else (np.nan, 0)
        for name, task, keys in [("Paper limitations", "E3s", ["L1", "L2", "L3", "L4"]),
                                 ("Critical insight", "E5s", [f"C{i}" for i in range(1, 10)])]:
            g = short[(short.model_id == m)] if not short.empty else short
            if len(g) and "task" in g:
                g = g[g.task == task]
            ks = [k for k in keys if k in g.columns]
            g = g.dropna(subset=ks) if ks else g.iloc[0:0]
            row[name] = (((g[ks] == "yes").to_numpy().mean()), len(g)) if len(g) else (np.nan, 0)
        out[m] = {k: {"score": (None if v[0] is None or np.isnan(v[0]) else float(v[0])), "n": int(v[1])}
                  for k, v in row.items()}
    return out


def cell_shown(cell: dict, cat: str) -> bool:
    """A heatmap cell is drawn only with enough reviews (3 for a critique, 5 otherwise)."""
    need = 3 if cat in ("Paper limitations", "Critical insight") else 5
    return cell["score"] is not None and cell["n"] >= need


def n_shown(prof_m: dict) -> int:
    return sum(cell_shown(v, c) for c, v in prof_m.items())


def figure(prof: dict, name: str) -> None:
    models = [m for m in MODELS if n_shown(prof[m]) >= 4]
    cats = [c[1] for c in CATS]
    mat = np.array([[prof[m][c]["score"] if cell_shown(prof[m][c], c) else np.nan
                     for c in cats] for m in models])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f3f7fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    row_h = 0.95 if len(models) <= 6 else 0.74  # keep the results column on one page
    fig, ax = plt.subplots(figsize=(13.5, 1.6 + row_h * len(models)))
    shown = np.where(np.isnan(mat), 0, mat)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, m in enumerate(models):
        for j, c in enumerate(cats):
            v = mat[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="white",
                                           edgecolor="white", lw=0, zorder=2))
            else:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=22,
                        fontweight="bold", color="white" if v >= 0.62 else "#1d1d1b")
    for j in range(len(cats) + 1):
        ax.axvline(j - .5, color="white", lw=3)
    for i in range(len(models) + 1):
        ax.axhline(i - .5, color="white", lw=3)
    for x in (2.5, 4.5):
        ax.axvline(x, color="#1f3a5f", lw=3.5)
    ax.set_xticks(range(len(cats)), [c.replace(" ", "\n", 1) if len(c) > 12 else c for c in cats], fontsize=16, color="#1d1d1b")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=17, color="#1d1d1b")
    groups = [("WITH TELLS", 1.0), ("REALISTIC (E8)", 3.5), ("CRITIQUE", 5.5)]
    for g, x in groups:
        ax.text(x, -1.45, g, ha="center", va="bottom", fontsize=17, fontweight="bold", color="#1f3a5f")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="fable")
    a = ap.parse_args()
    prof = compute(a.judge)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"profile_{a.judge}.json").write_text(json.dumps(prof, indent=1))
    figure(prof, f"fig_profile_{a.judge}")
    for m, row in prof.items():
        cells = []
        for c, v in row.items():
            s = "-" if v["score"] is None else f"{v['score']:.0%}"
            cells.append(f"{c[:10]}={s}({v['n']})")
        print(f"{LABEL[m]:18s}", "  ".join(cells))
