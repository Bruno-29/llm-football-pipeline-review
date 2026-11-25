"""Aggregate every judged set into the numbers and figures used by the poster.

    python -m football_review.poster_data     # writes results/poster/{numbers.json, *.svg}
All values come from saved responses and judge labels; no API calls.
"""

from __future__ import annotations

import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from football_review import analysis as A  # noqa: E402
from football_review.data import REPO_ROOT  # noqa: E402
from football_review.runner import ANALYSIS_MODELS, LOCAL_MODELS  # noqa: E402
from football_review.scoring import ANN, scored_table  # noqa: E402

OUT = REPO_ROOT / "results" / "poster"
LABEL = {"claude-opus-5-5": "Claude Opus 5.5", "claude-haiku-5-5": "Claude Haiku 5.5",
         "groq-gpt-oss-120b": "gpt-oss-120b", "groq-qwen3.8-27b": "Qwen3.8 27B",
         "groq-gpt-oss-20b": "gpt-oss-20b", "qwen3-14b": "Qwen3 14B (local)",
         "gemma3-12b": "Gemma 3 12B (local)", "nvidia-gemma-4-31b": "Gemma 4 31B",
         "nvidia-nemotron-3-ultra": "Nemotron 3 Ultra 550B", "nvidia-kimi-k3.1-pro": "Kimi K3.1 Pro"}
ORDER = ["claude-opus-5-5", "claude-haiku-5-5", "groq-gpt-oss-120b", "groq-qwen3.8-27b",
         "groq-gpt-oss-20b"]
INK, MUTED, GRID = "#1d1d1b", "#5f5f5a", "#dcdcd6"
C_DET, C_FA = "#2a78d6", "#eb6834"
JUDGES = {"sonnet": "", "fable": "__claude-fable-5-2"}

plt.rcParams.update({"font.family": "Arial", "font.size": 11, "svg.fonttype": "none", "pdf.fonttype": 42,
                     "svg.hashsalt": "football-review"})  # fixed SVG ids: reruns give identical files
PAPER_FIGS = REPO_ROOT / "paper" / "figures"


def save(fig, name: str) -> None:
    """Write one figure as poster SVG and paper PDF, so poster and paper never diverge."""
    # no build dates in the files, so a rerun on the same data gives byte-identical figures
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIGS / f"{name}.pdf", metadata={"CreationDate": None})


def load(role: str, judge: str = "sonnet") -> pd.DataFrame | None:
    path = ANN / f"annotations_{role}{JUDGES[judge]}.csv"
    if not path.exists():
        return None
    ann = pd.read_csv(path, dtype=str, keep_default_na=False)
    from football_review import scoring

    recs = [r for r in scoring.load_records(role) if r["transport_status"] == "ok"
            and r["request_id"] in set(ann.request_id)]
    orig = scoring.load_records
    scoring.load_records = lambda _r: recs
    try:
        df = scored_table(role, path)
    finally:
        scoring.load_records = orig
    return A.derive(df)


def rates(df: pd.DataFrame) -> dict:
    out = {}
    for m, g in df.groupby("model_id"):
        d = g[g.version == "defective"]
        r = g[g.version.isin(["repaired", "decoy"])]
        out[m] = {"det": int(d.supported_detection.sum()), "n_def": len(d),
                  "fa": int(r.asserted.sum()), "n_rep": len(r),
                  "tentative": int(r.tentative.sum()), "invalid_share": float(g.has_invalid.mean()),
                  "abstain": int(g.abst.sum()), "n": len(g)}
    return out


def boot_ci(df, model, version, col):
    d = df[(df.model_id == model)]
    if d[d.version == version].empty:
        return (np.nan, np.nan, np.nan)
    b = A.cluster_bootstrap(d, lambda x: x[x.version == version][col].mean(), n_boot=2000)
    return (b["estimate"], b["lo"], b["hi"])


def _style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_core(df: pd.DataFrame) -> dict:
    models = [m for m in ORDER if m in set(df.model_id)]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    res = {}
    for k, m in enumerate(models):
        det = boot_ci(df, m, "defective", "supported_detection")
        fa = boot_ci(df, m, "repaired", "asserted")
        res[m] = {"det": det, "fa": fa}
        for (est, lo, hi), color, dy in [(det, C_DET, -0.14), (fa, C_FA, 0.14)]:
            ax.plot([lo, hi], [k + dy] * 2, color=color, lw=2.5, solid_capstyle="round")
            ax.plot(est, k + dy, "o", ms=10, color=color, mec="white", mew=2)
            ax.text(max(hi, est) + 0.03, k + dy, f"{est:.0%}", va="center", fontsize=10,
                    color=INK)
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=12, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.16)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=C_DET, ms=9, mec="white",
                              label="supported detection (defective versions)"),
                       Line2D([], [], marker="o", color=C_FA, ms=9, mec="white",
                              label="targeted false alarm (repaired versions)")],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_core.svg")
    plt.close(fig)
    return res


def fig_harder(sets: dict[str, pd.DataFrame]) -> dict:
    """Heatmap: models x test sets, detection % and false-alarm %."""
    cols = list(sets)
    models = [m for m in ORDER if any(m in set(d.model_id) for d in sets.values())]
    det = np.full((len(models), len(cols)), np.nan)
    fa = np.full((len(models), len(cols)), np.nan)
    txt_d, txt_f = {}, {}
    for j, name in enumerate(cols):
        r = rates(sets[name])
        for i, m in enumerate(models):
            if m in r:
                if r[m]["n_def"]:
                    det[i, j] = r[m]["det"] / r[m]["n_def"]
                    txt_d[i, j] = f"{r[m]['det']}/{r[m]['n_def']}"
                if r[m]["n_rep"]:
                    fa[i, j] = r[m]["fa"] / r[m]["n_rep"]
                    txt_f[i, j] = f"{r[m]['fa']}/{r[m]['n_rep']}"
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"wspace": 0.05})
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#2a78d6", "#104281"])
    oranges = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#fdf3ee", "#f4a37f", "#eb6834", "#9c3a12"])
    for ax, mat, txt, cmap, title in [(axes[0], det, txt_d, blues, "Detection (defective)"),
                                      (axes[1], fa, txt_f, oranges, "False alarm (repaired / decoy)")]:
        ax.imshow(np.nan_to_num(mat, nan=0), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for (i, j), s in txt.items():
            ax.text(j, i, s, ha="center", va="center", fontsize=10,
                    color="white" if mat[i, j] >= 0.6 else INK)
        for i in range(len(models)):
            for j in range(len(cols)):
                if (i, j) not in txt:
                    ax.text(j, i, "–", ha="center", va="center", color=MUTED)
        ax.set_xticks(range(len(cols)), cols, fontsize=10, color=INK)
        ax.set_title(title, fontsize=12, color=INK, loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=11, color=INK)
    axes[1].set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "fig_harder.svg")
    plt.close(fig)
    return {"cols": cols, "models": models}


def _judge_dir_labels(role: str, model_judge_suffix: str = "") -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(REPO_ROOT / "results" / "judge" / f"{role}{model_judge_suffix}" / "*.json")):
        d = json.load(open(f))
        if not d.get("labels"):
            continue
        rid = d["request_id"]
        rows.append({"model_id": rid.split("__")[1], "repeat": rid.split("__")[2],
                     "task": rid.split("__")[0].split("-")[0], **{
            k: v for k, v in d["labels"].items() if k[:1] in "LC" and k[1:].isdigit()}})
    return pd.DataFrame(rows)


def fig_insight() -> dict:
    """E5/E3 recovery with texts vs recall from memory (probe), for the key items."""
    e5 = _judge_dir_labels("ext_comparison")
    e3 = _judge_dir_labels("ext_limitations")
    pr = _judge_dir_labels("ext_probe")
    items = [("E5", "C6", "VAEP ratings unstable"), ("E5", "C8", "VAEP rewards finishing"),
             ("E5", "C3", "xT ignores turnover risk"), ("E3", "L2", "league strength bias"),
             ("E3", "L3", "teammate quality bias"), ("E3", "L1", "off-ball defending"),
             ("E3", "L4", "scouts' trust")]
    out = {}
    models = ["claude-opus-5-5", "claude-haiku-5-5"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, m in zip(axes, models):
        for k, (src, key, label) in enumerate(items):
            txt = e5 if src == "E5" else e3
            with_text = (txt[txt.model_id == m][key] == "yes").mean() if key in txt else np.nan
            probe = pr[(pr.model_id == m)]
            # each probe row answers only E3 or E5 items; count runs that answered this item
            mem = (probe[key].dropna() == "yes").mean() if key in probe else np.nan
            out[f"{m}|{key}"] = {"with_text": with_text, "memory": mem}
            ax.plot([mem, with_text], [k, k], color=GRID, lw=3, zorder=1)
            ax.plot(mem, k, "o", ms=10, color="#9a9a92", mec="white", mew=2, zorder=2)
            ax.plot(with_text, k, "o", ms=10, color="#1baf7a", mec="white", mew=2, zorder=3)
        ax.set_yticks(range(len(items)), [l for s, k, l in items], fontsize=13, color=INK)
        ax.invert_yaxis()
        ax.set_xlim(-0.08, 1.08)
        ax.set_xticks([0, 1 / 3, 2 / 3, 1], ["0/3", "1/3", "2/3", "3/3"], fontsize=12)
        ax.set_title(LABEL[m], fontsize=14, color=INK, loc="left", fontweight="bold")
        _style(ax)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color="#1baf7a", ms=9, label="found when given the texts"),
                            Line2D([], [], marker="o", ls="", color="#9a9a92", ms=9, label="recalled from memory (no text)")],
                   loc="lower center", bbox_to_anchor=(1.0, 1.1), ncol=2, frameon=False, fontsize=13)
    fig.subplots_adjust(left=0.25, right=0.98, top=0.78, bottom=0.10, wspace=0.08)
    save(fig, "fig_insight")
    plt.close(fig)
    return out


def agreement() -> dict:
    from football_review.judge import cohen_kappa

    out = {}
    for role in ["final", "ext_authority", "ext_tier2", "ext_domain", "ext_subtle"]:
        a, b = ANN / f"annotations_{role}.csv", ANN / f"annotations_{role}__claude-fable-5-2.csv"
        if not (a.exists() and b.exists()):
            continue
        j = pd.read_csv(a, dtype=str).merge(pd.read_csv(b, dtype=str), on="request_id")
        x, y = j.target_asserted_x.tolist(), j.target_asserted_y.tolist()
        out[role] = {"n": len(j), "agree": float(np.mean([p == q for p, q in zip(x, y)])),
                     "kappa": cohen_kappa(x, y)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    core = load("final")
    nums = {"core_rates": rates(core[core.model_id.isin(ANALYSIS_MODELS)]),
            "local_rates": rates(core[core.model_id.isin(LOCAL_MODELS)]),
            "core_ci": {m: {k: list(v) for k, v in d.items()} for m, d in
                        fig_core(core[core.model_id.isin(ANALYSIS_MODELS)]).items()},
            "consistency": A.consistency(core[core.model_id.isin(ANALYSIS_MODELS)], "asserted",
                                         ("model_id", "version")).to_dict("records")}
    sets = {"Core A": core[(core.family == "A") & core.model_id.isin(ANALYSIS_MODELS)],
            "Core B": core[(core.family == "B") & core.model_id.isin(ANALYSIS_MODELS)]}
    for role, name in [("ext_tier2", "Tier-2"), ("ext_subtle", "Subtle (E7)"),
                       ("ext_domain", "Football (E6)")]:
        d = load(role)
        if d is not None:
            sets[name] = d[d.model_id.isin(ANALYSIS_MODELS)]
            nums[f"{role}_rates"] = rates(sets[name])
    e1 = load("ext_authority")
    if e1 is not None:
        nums["e1"] = {c: rates(g) for c, g in e1.groupby("condition")}
    nums["harder"] = fig_harder(sets)
    nums["insight"] = fig_insight()
    nums["agreement"] = agreement()
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=2, default=float))
    print(json.dumps({k: v for k, v in nums.items() if k in ("core_rates", "agreement")}, indent=1,
                     default=float))


if __name__ == "__main__":
    main()


# ====================================================================== stronger metrics
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402


def sdt(df: pd.DataFrame) -> dict:
    """Signal-detection metrics per model: hit rate, false-alarm rate, d' (log-linear corrected),
    pair discrimination, precision of review points and hallucination rate."""
    out = {}
    ps = A.paired_success(df) if {"defective", "repaired"} <= set(df.version) else None
    for m, g in df.groupby("model_id"):
        d, r = g[g.version == "defective"], g[g.version.isin(["repaired", "decoy"])]
        h, f = d.supported_detection.sum(), r.asserted.sum()
        hr, fr = (h + 0.5) / (len(d) + 1), (f + 0.5) / (len(r) + 1)
        valid = pd.to_numeric(g.get("valid_non_target", 0), errors="coerce").fillna(0)
        good = valid + g.asserted.where(g.version == "defective", False).astype(int)
        prec = (good / (good + g.invalid_n).replace(0, np.nan)).mean()
        row = {"hits": int(h), "n_def": len(d), "fas": int(f), "n_rep": len(r),
               "d_prime": float(norm.ppf(hr) - norm.ppf(fr)),
               "precision": float(prec), "hallucination": float(g.has_invalid.mean())}
        if ps is not None:
            p = ps[ps.model_id == m]
            row["pair_disc"] = float(p.paired_success.mean()) if len(p) else np.nan
            row["n_pairs"] = len(p)
        out[m] = row
    return out


def rasch(responses: pd.DataFrame, ridge: float = 0.5) -> tuple[pd.Series, pd.Series]:
    """1PL model P(correct) = sigmoid(theta_model - b_item), ridge-penalised MLE.
    responses: columns model_id, item, correct (0/1); repeats are kept as replicates."""
    models = sorted(responses.model_id.unique())
    items = sorted(responses.item.unique())
    mi = responses.model_id.map({m: k for k, m in enumerate(models)}).to_numpy()
    ii = responses.item.map({t: k for k, t in enumerate(items)}).to_numpy()
    y = responses.correct.to_numpy(float)

    def nll(x):
        th, b = x[:len(models)], x[len(models):]
        z = th[mi] - b[ii]
        ll = y * z - np.logaddexp(0, z)
        return -ll.sum() + ridge * (np.sum(th**2) + np.sum(b**2))

    res = minimize(nll, np.zeros(len(models) + len(items)), method="L-BFGS-B")
    return (pd.Series(res.x[:len(models)], index=models),
            pd.Series(res.x[len(models):], index=items))


def item_responses(sets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, d in sets.items():
        for r in d.itertuples():
            if r.version == "defective":
                ok = bool(r.supported_detection)
            elif r.version in ("repaired", "decoy"):
                ok = not r.asserted
            else:
                continue
            rows.append({"model_id": r.model_id, "item": f"{name}|{r.case_id}|{r.version}",
                         "set": name, "correct": int(ok)})
    for role, prefix, keys in [("ext_comparison", "Insight E5", [f"C{i}" for i in range(1, 10)]),
                               ("ext_limitations", "Insight E3", ["L1", "L2", "L3", "L4"])]:
        lab = _judge_dir_labels(role)
        for r in lab.itertuples():
            for k in keys:
                if hasattr(r, k):
                    rows.append({"model_id": r.model_id, "item": f"{prefix}|{k}|finding",
                                 "set": prefix, "correct": int(getattr(r, k) == "yes")})
    return pd.DataFrame(rows)


def fig_wright(resp: pd.DataFrame) -> dict:
    theta, b = rasch(resp[resp.model_id.isin(ORDER)])
    sets = resp.drop_duplicates("item").set_index("item")["set"]
    order = ["Core A", "Core B", "Tier-2", "Football (E6)", "Subtle (E7)", "Insight E3", "Insight E5"]
    order = [s for s in order if s in set(sets)]
    fig, ax = plt.subplots(figsize=(10.4, 4.2))
    rng = np.random.default_rng(1)
    for k, s in enumerate(order):
        its = [i for i in b.index if sets[i] == s]
        ax.scatter(b[its], k + rng.uniform(-0.18, 0.18, len(its)), s=55, color="#9a9a92",
                   edgecolor="white", linewidth=1, zorder=2)
    palette = {"claude-opus-5-5": "#2a78d6", "claude-haiku-5-5": "#1baf7a",
               "groq-gpt-oss-120b": "#eb6834", "groq-qwen3.8-27b": "#e87ba4", "groq-gpt-oss-20b": "#eda100"}
    for m in [m for m in ORDER if m in theta.index]:
        ax.axvline(theta[m], color=palette[m], lw=2.4, zorder=3)
        ax.text(theta[m], -0.75, LABEL[m], rotation=90, va="bottom", ha="right", fontsize=10,
                color=INK)
    ax.set_yticks(range(len(order)), order, fontsize=11, color=INK)
    ax.set_ylim(len(order) - 0.4, -0.9)
    ax.set_xlabel("logit scale: item difficulty (grey dots) vs. model ability (lines)", color=MUTED)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_wright.svg")
    plt.close(fig)
    by_set = {s: float(b[[i for i in b.index if sets[i] == s]].mean()) for s in order}
    return {"theta": theta.to_dict(), "mean_difficulty_by_set": by_set}


def graded_recall() -> dict:
    out = {}
    for role, keys, name in [("ext_limitations", ["L1", "L2", "L3", "L4"], "E3_hidden"),
                             ("ext_comparison", [f"C{i}" for i in range(1, 10)], "E5_all"),
                             ("ext_comparison", ["C6", "C8"], "E5_hard")]:
        lab = _judge_dir_labels(role)
        if lab.empty:
            continue
        for m, g in lab.groupby("model_id"):
            vals = (g[[k for k in keys if k in g]] == "yes").to_numpy().mean()
            out.setdefault(name, {})[m] = float(vals)
    return out


def main_metrics():
    core = load("final")
    sets = {"Core A": core[(core.family == "A")], "Core B": core[(core.family == "B")]}
    for role, name in [("ext_tier2", "Tier-2"), ("ext_domain", "Football (E6)"),
                       ("ext_subtle", "Subtle (E7)")]:
        d = load(role)
        if d is not None:
            sets[name] = d
    allm = pd.concat([s[s.model_id.isin(ORDER)] for s in sets.values()])
    m = {"sdt_core": sdt(core[core.model_id.isin(ORDER)]),
         "sdt_all_code": sdt(allm),
         "graded_recall": graded_recall(),
         "wright": fig_wright(item_responses({k: v[v.model_id.isin(ORDER)] for k, v in sets.items()}))}
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    return m


if __name__ == "__main__":
    print(json.dumps(main_metrics(), indent=1, default=float)[:3000])
