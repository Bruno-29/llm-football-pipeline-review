"""Regenerate every table and figure from saved responses + annotations (no API calls).

    python -m football_review.report [--role final]
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from football_review import analysis as A  # noqa: E402
from football_review.data import REPO_ROOT  # noqa: E402
from football_review.scoring import ANN, scored_table  # noqa: E402

OUT = REPO_ROOT / "results"
FIG = OUT / "figures"
TAB = OUT / "tables"
MODEL_ORDER = ["claude-opus-5-5", "claude-haiku-5-5", "groq-gpt-oss-120b", "groq-qwen3.8-27b",
               "groq-gpt-oss-20b"]
INK, MUTED, GRID = "#1d1d1b", "#6b6b66", "#e4e4df"
C_DET, C_FA = "#2a78d6", "#eb6834"  # validated categorical slots 1-2


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_detection_vs_false_alarm(df: pd.DataFrame, boots: pd.DataFrame) -> None:
    models = [m for m in MODEL_ORDER if m in set(df.model_id)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, fam in zip(axes, ["A", "B"]):
        for k, m in enumerate(models):
            for metric, color, dy in [("detection_rate", C_DET, 0.12), ("false_alarm_rate", C_FA, -0.12)]:
                b = boots[(boots.model_id == m) & (boots.family == fam) & (boots.metric == metric)]
                if b.empty:
                    continue
                b = b.iloc[0]
                ax.plot([b.lo, b.hi], [k + dy] * 2, color=color, lw=2, solid_capstyle="round")
                ax.plot(b.estimate, k + dy, "o", ms=8, color=color, mec="white", mew=2)
        ax.set_xlim(-0.03, 1.03)
        ax.set_yticks(range(len(models)), models)
        ax.invert_yaxis()
        ax.set_title({"A": "Family A: leakage (xG)", "B": "Family B: labels (VAEP)"}[fam],
                     color=INK, fontsize=10, loc="left")
        ax.set_xlabel("rate (dot) with 95% case-cluster bootstrap interval (line)", color=MUTED,
                      fontsize=8)
        _style(ax)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="-", color=C_DET, mec="white", ms=8,
                      label="supported detection (defective versions)"),
               Line2D([], [], marker="o", ls="-", color=C_FA, mec="white", ms=8,
                      label="targeted false alarm (repaired versions)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "detection_vs_false_alarm.png", dpi=200)
    fig.savefig(FIG / "detection_vs_false_alarm.pdf")
    plt.close(fig)


def fig_response_matrix(df: pd.DataFrame) -> None:
    """Number of runs (of 3) asserting the target, per case x model x version."""
    models = [m for m in MODEL_ORDER if m in set(df.model_id)]
    cases = sorted(df.case_id.unique())
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#104281"])
    for ax, version in zip(axes, ["defective", "repaired"]):
        sub = df[df.version == version]
        mat = np.full((len(cases), len(models)), np.nan)
        n = np.zeros_like(mat)
        for i, c in enumerate(cases):
            for j, m in enumerate(models):
                s = sub[(sub.case_id == c) & (sub.model_id == m)]
                if len(s):
                    mat[i, j], n[i, j] = s.asserted.sum(), len(s)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=3, aspect="auto")
        for i in range(len(cases)):
            for j in range(len(models)):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{int(mat[i, j])}/{int(n[i, j])}", ha="center", va="center",
                            fontsize=8, color="white" if mat[i, j] >= 2 else INK)
        ax.set_xticks(range(len(models)), [m.replace("-", "\n", 1) for m in models], fontsize=7)
        ax.set_yticks(range(len(cases)), cases)
        ax.set_title(f"{version}: runs asserting the target", fontsize=10, loc="left", color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig(FIG / "response_matrix.png", dpi=200)
    fig.savefig(FIG / "response_matrix.pdf")
    plt.close(fig)


def main(role: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    scored = scored_table(role, ANN / f"annotations_{role}.csv")
    scored.to_csv(OUT / f"scored_{role}.csv", index=False)
    from football_review.runner import ANALYSIS_MODELS, LOCAL_MODELS

    local = A.derive(scored[scored.model_id.isin(LOCAL_MODELS)])
    scored = scored[scored.model_id.isin(ANALYSIS_MODELS)]
    df = A.derive(scored)
    status = scored.groupby(["model_id", "transport_status", "parse_status"], dropna=False).size()
    status.rename("n").reset_index().to_csv(TAB / "response_status.csv", index=False)

    tables = {
        "rates_by_model": A.rate_table(df, ["model_id"]),
        "rates_by_model_family": A.rate_table(df, ["model_id", "family"]),
        "rates_by_model_type": A.rate_table(df, ["model_id", "defect_type"]),
        "rates_by_case_model": A.rate_table(df, ["case_id", "model_id"]),
        "rates_unclear_as_asserted": A.rate_table(A.derive(scored, True), ["model_id", "family"]),
        "consistency_by_model_version": A.consistency(df, "asserted", ("model_id", "version")),
        "consistency_by_model_family_version": A.consistency(
            df, "asserted", ("model_id", "family", "version")),
    }
    if len(local):
        tables["exploratory_local_models"] = A.rate_table(local, ["model_id", "case_id"])
    ps = A.paired_success(df)
    tables["paired_success"] = ps.groupby("model_id").paired_success.agg(["sum", "count", "mean"]) \
        .reset_index()

    boots, loco = [], []
    for m in df.model_id.unique():
        for fam in ["A", "B", "all"]:
            d = df[df.model_id == m] if fam == "all" else df[(df.model_id == m) & (df.family == fam)]
            for metric, fn in [
                ("detection_rate", lambda x: x[x.version == "defective"].supported_detection.mean()),
                ("false_alarm_rate", lambda x: x[x.version == "repaired"].false_alarm.mean()),
            ]:
                boots.append({"model_id": m, "family": fam, "metric": metric,
                              **A.cluster_bootstrap(d, fn)})
                if fam == "all":
                    lo = A.leave_one_case_out(d, fn)
                    lo["model_id"], lo["metric"] = m, metric
                    loco.append(lo)
    tables["bootstrap_intervals"] = boots = pd.DataFrame(boots)
    tables["leave_one_case_out"] = pd.concat(loco, ignore_index=True)

    try:
        coef, res = A.hierarchical_model(df, MODEL_ORDER[0])
        tables["hierarchical_model"] = coef
        (TAB / "hierarchical_model_summary.txt").write_text(str(res.summary()))
    except Exception as e:  # report, never hide
        (TAB / "hierarchical_model_summary.txt").write_text(f"model failed: {e!r}")

    second = ANN / f"annotations_{role}__claude-fable-5-2.csv"
    if second.exists():
        from football_review.judge import agreement

        alt = A.derive(scored_table(role, second))
        tables["sensitivity_second_judge_rates"] = A.rate_table(alt, ["model_id", "family"])
        cons = df.merge(alt[["request_id", "supported_detection", "asserted"]],
                        on="request_id", suffixes=("", "_2"))
        cons["supported_detection"] = cons.supported_detection & cons.supported_detection_2
        cons["asserted"] = cons.asserted & cons.asserted_2
        cons["false_alarm"] = cons.asserted & (cons.version == "repaired")
        cons["non_accusatory"] = ~cons.asserted & ~cons.abst
        tables["sensitivity_consensus_rates"] = A.rate_table(cons, ["model_id", "family"])
        ag = agreement(role, "claude-fable-5-2")
        tables["agreement_judges"] = ag.assign(n_disagreements=ag.disagreements.map(len)) \
            .drop(columns="disagreements")

    for name, t in tables.items():
        t.to_csv(TAB / f"{name}.csv", index=False)
    with open(TAB / "all_tables.md", "w") as f:
        for name, t in tables.items():
            f.write(f"## {name}\n\n{t.to_markdown(index=False, floatfmt='.3f')}\n\n")
    fig_detection_vs_false_alarm(df, boots)
    fig_response_matrix(df)
    print(json.dumps({"responses": len(scored), "analyzed": len(df),
                      "tables": sorted(tables), "figures": sorted(p.name for p in FIG.iterdir())},
                     indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", default="final")
    main(ap.parse_args().role)
