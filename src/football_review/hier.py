"""Hierarchical logistic models on E8 (buried, no-tell), as planned on the analysis slide.

Detection:        logit P(supported detection | defective) = b0 + b_LLM + b_family + u_case
False accusation: logit P(has wrong claim)                 = b0 + b_LLM + b_version + b_family + u_case
Bayesian mixed GLM (variational Bayes, statsmodels); case random intercept ~ item difficulty.
Only models with >= 20 E8 reviews; reference = Claude Opus 5.5.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from football_review.data import REPO_ROOT
from football_review.poster_data import LABEL, load

REF = "claude-opus-5-5"


def fit(df: pd.DataFrame, y: str, extra: str) -> pd.DataFrame:
    d = df.copy()
    d["y"] = d[y].astype(int)
    levels = [REF] + sorted(set(d.model_id) - {REF})
    d["llm"] = pd.Categorical(d.model_id, categories=levels)
    m = BinomialBayesMixedGLM.from_formula(f"y ~ C(llm){extra}", {"case": "0 + C(case_id)"}, d,
                                           vcp_p=1.0, fe_p=2.0)
    r = m.fit_vb()
    t = pd.DataFrame({"term": m.exog_names, "mean": r.fe_mean, "sd": r.fe_sd})
    t["lo95"], t["hi95"] = t["mean"] - 1.96 * t["sd"], t["mean"] + 1.96 * t["sd"]
    t.loc[len(t)] = {"term": "case random-intercept SD (log)", "mean": float(r.vcp_mean[0]),
                     "sd": float(r.vcp_sd[0]), "lo95": np.nan, "hi95": np.nan}
    return t


def main():
    e8 = load("ext_buried", "fable")
    keep = e8.model_id.value_counts()
    e8 = e8[e8.model_id.isin(keep[keep >= 20].index)]
    det = fit(e8[e8.version == "defective"], "supported_detection", " + C(family)")
    fa = fit(e8, "has_invalid", " + C(version) + C(family)")
    out = REPO_ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(out / "hier_e8_detection.csv", index=False)
    fa.to_csv(out / "hier_e8_false_accusation.csv", index=False)
    pd.set_option("display.width", 160)
    print("models:", {LABEL.get(m, m): int(n) for m, n in keep[keep >= 20].items()})
    print("\nDETECTION (defective modules), log-odds vs Opus\n", det.round(2).to_string(index=False))
    print("\nWRONG CLAIM (all modules), log-odds vs Opus\n", fa.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
