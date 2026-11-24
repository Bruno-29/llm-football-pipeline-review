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

from football_review.poster_data import LABEL, OUT, _judge_dir_labels, load  # noqa: E402

MODELS = ["groq-gpt-oss-20b", "groq-qwen3.8-27b", "groq-gpt-oss-120b", "claude-haiku-5-5",
          "claude-opus-5-5"]
CATS = [("CODE", "Code bugs", "balanced accuracy on core, tier-2 and subtle pairs"),
        ("CODE", "Football semantics", "balanced accuracy on football-semantic pairs (E6)"),
        ("CODE", "Decoys", "suspicious-but-correct code not accused"),
        ("CRITIQUE", "Paper limitations", "recall of the 4 hidden author limitations (E3)"),
        ("CRITIQUE", "Critical insight", "recall of 9 published xT-vs-VAEP findings (E5)"),
        ("QUALITY", "Precision", "valid points / all points in code reviews"),
        ("QUALITY", "No false claims", "code reviews without a factually wrong claim")]
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "svg.fonttype": "none"})


def _ba(df):
    d, r = df[df.version == "defective"], df[df.version == "repaired"]
    if d.empty or r.empty:
        return np.nan, 0
    return 0.5 * (d.supported_detection.mean() + (~r.asserted).mean()), len(d) + len(r)


def compute(judge: str = "sonnet") -> dict:
    code_parts = []
    core = load("final", judge)
    code_parts.append(core)
    sets = {}
    for role in ["ext_tier2", "ext_subtle", "ext_domain"]:
        sets[role] = load(role, judge)
    for role in ["ext_tier2", "ext_subtle"]:
        if sets[role] is not None:
            code_parts.append(sets[role][sets[role].version != "decoy"])
    code = pd.concat(code_parts)
    e6 = sets["ext_domain"]
    decoys = sets["ext_tier2"][sets["ext_tier2"].version == "decoy"] if sets["ext_tier2"] is not None else None
    suffix = "" if judge == "sonnet" else "__claude-fable-5-2"
    e3 = _judge_dir_labels("ext_limitations")
    e5 = _judge_dir_labels("ext_comparison", suffix)
    allcode = pd.concat([code] + ([e6] if e6 is not None else []))
    other = None
    if judge == "sonnet":
        parts = [load("final", "fable")] + [load(r, "fable") for r in ("ext_tier2", "ext_subtle", "ext_domain")]
        other = pd.concat([x for x in parts if x is not None])
    out = {}
    for m in MODELS:
        row = {}
        row["Code bugs"] = _ba(code[code.model_id == m])
        row["Football semantics"] = _ba(e6[e6.model_id == m]) if e6 is not None else (np.nan, 0)
        if decoys is not None and (decoys.model_id == m).any():
            g = decoys[decoys.model_id == m]
            row["Decoys"] = ((~g.asserted).mean(), len(g))
        else:
            row["Decoys"] = (np.nan, 0)
        for name, lab, keys in [("Paper limitations", e3, ["L1", "L2", "L3", "L4"]),
                                ("Critical insight", e5, [f"C{i}" for i in range(1, 10)])]:
            g = lab[lab.model_id == m] if not lab.empty else lab
            row[name] = (((g[keys] == "yes").to_numpy().mean()), len(g)) if len(g) else (np.nan, 0)
        g = allcode[allcode.model_id == m]
        valid = pd.to_numeric(g.get("valid_non_target"), errors="coerce").fillna(0)
        good = valid + (g.asserted & (g.version == "defective")).astype(int)
        prec = (good / (good + g.invalid_n).replace(0, np.nan))
        row["Precision"] = (prec.mean(), int(prec.notna().sum()))
        row["No false claims"] = ((~g.has_invalid).mean(), len(g)) if len(g) else (np.nan, 0)
        if other is not None:  # strict: a review counts as containing a false claim only if both judges say so
            o = other[other.model_id == m].set_index("request_id")["has_invalid"]
            both = g.set_index("request_id")["has_invalid"] & o.reindex(g.request_id).fillna(False).to_numpy()
            row["No false claims (both judges)"] = ((~both).mean(), len(g)) if len(g) else (np.nan, 0)
        out[m] = {k: {"score": (None if np.isnan(v[0]) else float(v[0])), "n": int(v[1])}
                  for k, v in row.items()}
    return out


def figure(prof: dict, path) -> None:
    models = MODELS
    cats = [c[1] for c in CATS]
    mat = np.array([[np.nan if prof[m][c]["score"] is None else prof[m][c]["score"] for c in cats]
                    for m in models])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f3f7fc", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    shown = np.where(np.isnan(mat), 0, mat)
    ax.imshow(shown, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, m in enumerate(models):
        for j, c in enumerate(cats):
            v = mat[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="#f1f1ee",
                                           edgecolor="white", hatch="///", lw=0))
                ax.text(j, i, "not run yet", ha="center", va="center", fontsize=10, color="#8a8a84")
            else:
                ax.text(j, i - 0.08, f"{v:.0%}", ha="center", va="center", fontsize=19,
                        fontweight="bold", color="white" if v >= 0.62 else "#1d1d1b")
                ax.text(j, i + 0.27, f"n={prof[m][c]['n']}", ha="center", va="center", fontsize=9,
                        color="white" if v >= 0.62 else "#5f5f5a")
    for j in range(len(cats) + 1):
        ax.axvline(j - .5, color="white", lw=3)
    for i in range(len(models) + 1):
        ax.axhline(i - .5, color="white", lw=3)
    for x in (2.5, 4.5):
        ax.axvline(x, color="#1f3a5f", lw=3.5)
    ax.set_xticks(range(len(cats)), cats, fontsize=13, color="#1d1d1b")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=14, color="#1d1d1b")
    groups = [("CODE", 1.0), ("CRITIQUE", 3.5), ("QUALITY", 5.5)]
    for g, x in groups:
        ax.text(x, -1.25, g, ha="center", va="bottom", fontsize=14, fontweight="bold", color="#1f3a5f")
    ax.text(-0.75, len(models) - 0.5, "stronger ↓", ha="right", va="bottom", fontsize=11,
            color="#5f5f5a", rotation=90)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="sonnet")
    a = ap.parse_args()
    prof = compute(a.judge)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"profile_{a.judge}.json").write_text(json.dumps(prof, indent=1))
    figure(prof, OUT / f"fig_profile_{a.judge}.svg")
    for m, row in prof.items():
        cells = []
        for c, v in row.items():
            s = "-" if v["score"] is None else f"{v['score']:.0%}"
            cells.append(f"{c[:10]}={s}({v['n']})")
        print(f"{LABEL[m]:18s}", "  ".join(cells))
