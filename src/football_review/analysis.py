"""Metrics, clustered uncertainty and an exploratory hierarchical response model.

Input: a scored table with one row per collected response:
  request_id, packet_id, case_id, version, defect_type, family, model_id, repeat,
  transport_status, target_asserted (yes/no/unclear), tentative_concern, correct_mechanism,
  correct_location, abstained, valid_non_target, invalid_criticism
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

SEED = 20261124


# ------------------------------------------------------------------ derived outcomes
def derive(scored: pd.DataFrame, unclear_as_asserted: bool = False) -> pd.DataFrame:
    df = scored[scored["transport_status"] == "ok"].copy()
    yes = {"yes", "unclear"} if unclear_as_asserted else {"yes"}
    df["asserted"] = df["target_asserted"].isin(yes)
    df["abst"] = df["abstained"] == "yes"
    df["supported_detection"] = df["asserted"] & (df["correct_mechanism"] == "yes") & \
        (df["correct_location"] == "yes")
    df["false_alarm"] = df["asserted"] & (df["version"] == "repaired")
    df["non_accusatory"] = ~df["asserted"] & ~df["abst"]
    df["tentative"] = df["tentative_concern"] == "yes"
    raw = df["invalid_criticism"] if "invalid_criticism" in df else pd.Series(0, index=df.index)
    df["invalid_n"] = pd.to_numeric(raw, errors="coerce").fillna(0)
    df["has_invalid"] = df["invalid_n"] > 0
    return df


def rate_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Detection on defective, false alarm on repaired; explicit denominators."""
    rows = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        d, r = g[g.version == "defective"], g[g.version == "repaired"]
        rows.append({**dict(zip(by, key)),
                     "n_defective": len(d), "detections": int(d.supported_detection.sum()),
                     "detection_rate": d.supported_detection.mean() if len(d) else np.nan,
                     "asserted_rate_defective": d.asserted.mean() if len(d) else np.nan,
                     "n_repaired": len(r), "false_alarms": int(r.false_alarm.sum()),
                     "false_alarm_rate": r.false_alarm.mean() if len(r) else np.nan,
                     "tentative_rate_repaired": r.tentative.mean() if len(r) else np.nan,
                     "abstention_rate": g.abst.mean(),
                     "share_with_invalid_criticism": g.has_invalid.mean(),
                     "mean_invalid_criticisms": g.invalid_n.mean()})
    return pd.DataFrame(rows)


def paired_success(df: pd.DataFrame) -> pd.DataFrame:
    """Same repeat index pairs (pre-registered rule)."""
    d = df[df.version == "defective"].set_index(["model_id", "case_id", "repeat"])
    r = df[df.version == "repaired"].set_index(["model_id", "case_id", "repeat"])
    j = d[["supported_detection"]].join(r[["non_accusatory"]], how="inner")
    j["paired_success"] = j.supported_detection & j.non_accusatory
    return j.reset_index()


# ------------------------------------------------------------------ consistency
def fleiss_kappa(counts: np.ndarray) -> float:
    """counts: subjects x categories, each row sums to the number of raters n."""
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    if len(counts) == 0 or not np.all(n == n[0]) or n[0] < 2:
        return np.nan
    n = n[0]
    p_j = counts.sum(axis=0) / counts.sum()
    P_i = (np.sum(counts**2, axis=1) - n) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), np.sum(p_j**2)
    if np.isclose(P_e, 1.0):
        return np.nan  # degenerate: a single category everywhere
    return (P_bar - P_e) / (1 - P_e)


def consistency(df: pd.DataFrame, outcome: str = "asserted",
                by: tuple[str, ...] = ("model_id", "version")) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(list(by)):
        key = key if isinstance(key, tuple) else (key,)
        exact, pairwise, counts = [], [], []
        for _, s in g.groupby("packet_id"):
            v = s[outcome].astype(int).to_numpy()
            if len(v) < 2:
                continue
            exact.append(len(set(v)) == 1)
            pairwise.append(np.mean([a == b for a, b in combinations(v, 2)]))
            if len(v) == 3:
                counts.append([int((v == 0).sum()), int((v == 1).sum())])
        rows.append({**dict(zip(by, key)), "n_items": len(exact),
                     "exact_agreement": np.mean(exact) if exact else np.nan,
                     "mean_pairwise_agreement": np.mean(pairwise) if pairwise else np.nan,
                     "prevalence": g[outcome].mean(),
                     "fleiss_kappa": fleiss_kappa(np.array(counts)) if counts else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ uncertainty
def cluster_bootstrap(df: pd.DataFrame, stat, n_boot: int = 2000, seed: int = SEED,
                      strata: str = "defect_type") -> dict:
    """Resample base cases with replacement within defect type, keeping all versions,
    models and repeats of a case together. stat(df) -> float."""
    rng = np.random.default_rng(seed)
    cases = df.groupby(strata)["case_id"].unique()
    parts = {c: g for c, g in df.groupby("case_id")}
    vals = []
    for _ in range(n_boot):
        sample = []
        for _, ids in cases.items():
            for k, c in enumerate(rng.choice(ids, size=len(ids), replace=True)):
                sample.append(parts[c].assign(case_id=f"{c}#{k}"))
        vals.append(stat(pd.concat(sample, ignore_index=True)))
    vals = np.array(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    return {"estimate": stat(df), "lo": np.percentile(vals, 2.5) if len(vals) else np.nan,
            "hi": np.percentile(vals, 97.5) if len(vals) else np.nan,
            "n_valid_resamples": len(vals)}


def leave_one_case_out(df: pd.DataFrame, stat) -> pd.DataFrame:
    return pd.DataFrame([{"dropped_case": c, "value": stat(df[df.case_id != c])}
                         for c in sorted(df.case_id.unique())])


# ------------------------------------------------------------------ response model
def hierarchical_model(df: pd.DataFrame, reference_model: str):
    """Exploratory Bayesian mixed logistic model (variational Bayes):
    asserted ~ LLM * defect_present + (1 | case). Returns (summary_table, result)."""
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    d = df.copy()
    d["y"] = d["asserted"].astype(int)
    d["defect"] = (d["version"] == "defective").astype(int)
    d["llm"] = pd.Categorical(d["model_id"],
                              categories=[reference_model] +
                              sorted(set(d.model_id) - {reference_model}))
    model = BinomialBayesMixedGLM.from_formula(
        "y ~ C(llm) * defect", {"case": "0 + C(case_id)"}, d, vcp_p=1.0, fe_p=2.0)
    res = model.fit_vb()
    names = model.exog_names
    table = pd.DataFrame({"term": names, "post_mean": res.fe_mean, "post_sd": res.fe_sd})
    table["lo95"] = table.post_mean - 1.96 * table.post_sd
    table["hi95"] = table.post_mean + 1.96 * table.post_sd
    return table, res
