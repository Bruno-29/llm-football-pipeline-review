"""Two compact poster charts from frozen labels (Fable): tells-vs-buried detection, invent-a-bug.

    python -m football_review.poster_figs
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from football_review.poster_data import LABEL, OUT, load, save  # noqa: E402

ORDER = ["nvidia-gemma-4-31b", "groq-gpt-oss-120b", "nvidia-nemotron-3-ultra", "nvidia-kimi-k3.1-pro",
         "claude-haiku-5-5", "claude-opus-5-5"]
INK, MUTED, GRID = "#1d1d1b", "#5f5f5a", "#dcdcd6"
BLUE, LIGHT, ORANGE = "#2a78d6", "#9ec5f4", "#eb6834"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "svg.fonttype": "none", "pdf.fonttype": 42})


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=12)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def main():
    prof = json.loads((OUT / "profile_fable.json").read_text())
    models = [m for m in ORDER if prof[m]["Buried detection"]["n"] >= 10]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for k, m in enumerate(models):
        a, b = prof[m]["Code bugs"]["score"], prof[m]["Buried detection"]["score"]
        ax.plot([b, a], [k, k], color=GRID, lw=4, zorder=1, solid_capstyle="round")
        ax.plot(a, k, "o", ms=11, color=LIGHT, mec="white", mew=2, zorder=2)
        ax.plot(b, k, "o", ms=11, color=BLUE, mec="white", mew=2, zorder=3)
    ax.set_yticks(range(len(models)), [LABEL[m].replace(" 550B", "") for m in models], fontsize=13, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.6, 1.03)
    _style(ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=LIGHT, ms=10, label="with tells"),
                       Line2D([], [], marker="o", ls="", color=BLUE, ms=10, label="buried, no output")],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=13)
    fig.tight_layout()
    save(fig, "fig_tells")
    plt.close(fig)

    e8 = load("ext_buried", "fable")
    inv = e8.groupby(["model_id", "version"]).has_invalid.agg(["mean", "size"]).unstack()
    models = [m for m in ORDER if m in inv.index and inv.loc[m, ("size", "defective")] >= 8
              and inv.loc[m, ("size", "repaired")] >= 8]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    h = 0.36
    for k, m in enumerate(models):
        a, b = inv.loc[m, ("mean", "defective")], inv.loc[m, ("mean", "repaired")]
        ax.barh(k - h / 2, a, height=h, color=LIGHT)
        ax.barh(k + h / 2, b, height=h, color=ORANGE)
        ax.text(b + 0.02, k + h / 2, f"{b:.0%}", va="center", fontsize=12, color=INK)
    ax.set_yticks(range(len(models)), [LABEL[m].replace(" 550B", "") for m in models], fontsize=13, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xticks([0, .25, .5, .75, 1])
    _style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=LIGHT, label="bug present"), Patch(color=ORANGE, label="bug already fixed")],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False, fontsize=13)
    fig.tight_layout()
    save(fig, "fig_invent")
    plt.close(fig)
    print("figures written:", [LABEL[m] for m in models])


if __name__ == "__main__":
    main()
