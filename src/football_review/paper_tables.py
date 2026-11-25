"""Tables 3 and the critique/reliability numbers quoted in the paper, from saved judge labels.

    python -m football_review.paper_tables
Writes results/tables/paper_rates.csv, paper_critique.csv and paper_consistency.csv and prints them.
No API calls: reads results/annotations/*.csv and results/judge/*/ only.
"""

from __future__ import annotations

import pandas as pd

from football_review.data import REPO_ROOT
from football_review.poster_data import LABEL, _judge_dir_labels, load
from football_review.profile import MODELS

OUT = REPO_ROOT / "results" / "tables"
SETS = {"final": "Core", "ext_tier2": "E4", "ext_domain": "E6", "ext_subtle": "E7", "ext_buried": "E8",
        "ext_authority": "E1"}
L_HIDDEN, L_VISIBLE = ["L1", "L2", "L3", "L4"], ["L5", "L6", "L7"]
C_ALL, C_HARD = [f"C{i}" for i in range(1, 10)], ["C6", "C8"]


def _frac(n: int, d: int) -> str:
    return f"{n}/{d}" if d else "--"


def rates() -> pd.DataFrame:
    """Supported detection, false alarms and wrong-claim shares per model and set (Fable judge)."""
    rows = []
    for role, name in SETS.items():
        df = load(role, "fable")
        if df is None:
            continue
        for m in MODELS:
            g = df[df.model_id == m]
            if g.empty:
                continue
            d, r, c = (g[g.version == v] for v in ("defective", "repaired", "decoy"))
            rows.append({"set": name, "model": LABEL[m],
                         "detection": _frac(int(d.supported_detection.sum()), len(d)),
                         "false_alarm_repaired": _frac(int(r.asserted.sum()), len(r)),
                         "false_alarm_decoy": _frac(int(c.asserted.sum()), len(c)),
                         "wrong_claim_defective": round(d.has_invalid.mean(), 3) if len(d) else None,
                         "wrong_claim_repaired": round(r.has_invalid.mean(), 3) if len(r) else None,
                         "wrong_claim_all": round(g.has_invalid.mean(), 3), "n": len(g)})
    return pd.DataFrame(rows)


def critique() -> pd.DataFrame:
    """Recall of reference limitations (E3) and comparison findings (E5), with texts and from memory."""
    rows = []
    for role, suffix, judge in [("ext_limitations", "", "sonnet"), ("ext_comparison", "", "sonnet"),
                                ("ext_comparison", "__claude-fable-5-2", "fable"),
                                ("ext_critique_short", "__claude-fable-5-2", "fable"),
                                ("ext_probe", "", "sonnet")]:
        lab = _judge_dir_labels(role, suffix)
        for (m, task), g in lab.groupby(["model_id", "task"]):
            row = {"task": task, "judge": judge, "model": LABEL.get(m, m), "runs": len(g)}
            for name, keys in [("hidden_limitations", L_HIDDEN), ("visible_limitations", L_VISIBLE),
                               ("comparison_findings", C_ALL), ("hard_findings", C_HARD)]:
                ks = [k for k in keys if k in g.columns]
                sub = g[ks].dropna(how="all") if ks else pd.DataFrame()
                row[name] = round((sub == "yes").to_numpy().mean(), 3) if len(sub) else None
            rows.append(row)
    return pd.DataFrame(rows)


def consistency() -> pd.DataFrame:
    """Share of (model, packet) cells on the core whose repeated runs agree on 'asserted'."""
    core = load("final", "fable")
    core = core[core.model_id.isin(MODELS)]
    cell = core.groupby(["model_id", "packet_id"]).asserted.agg(lambda x: x.nunique() == 1)
    per = cell.groupby(level=0).mean().rename(index=LABEL).round(3).rename("runs_agree").reset_index()
    per.loc[len(per)] = {"model_id": "ALL", "runs_agree": round(cell.mean(), 3)}
    return per.rename(columns={"model_id": "model"})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    for name, fn in [("paper_rates", rates), ("paper_critique", critique), ("paper_consistency", consistency)]:
        t = fn()
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}.csv\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
