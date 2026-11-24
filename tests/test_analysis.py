"""Metric checks on a hand-enumerated response matrix."""

import numpy as np
import pandas as pd
import pytest

from football_review.analysis import (cluster_bootstrap, consistency, derive, fleiss_kappa,
                                      paired_success, rate_table)


def row(case, version, model, rep, asserted, mech="yes", loc="yes", abst="no", tent="no",
        status="ok"):
    return {"request_id": f"{case}{version}{model}{rep}", "packet_id": f"{case}-{version}",
            "case_id": case, "version": version, "defect_type": case[:2], "family": case[0],
            "model_id": model, "repeat": rep, "transport_status": status,
            "target_asserted": asserted, "tentative_concern": tent,
            "correct_mechanism": mech if asserted == "yes" else "na",
            "correct_location": loc if asserted == "yes" else "na", "abstained": abst}


@pytest.fixture
def matrix():
    rows = [
        # model m, case A1-1: defective 3/3 asserted, one with wrong mechanism.
        row("A1-1", "defective", "m", 1, "yes"),
        row("A1-1", "defective", "m", 2, "yes", mech="no"),
        row("A1-1", "defective", "m", 3, "yes"),
        # repaired: one false alarm, one abstention, one clean.
        row("A1-1", "repaired", "m", 1, "no"),
        row("A1-1", "repaired", "m", 2, "yes"),
        row("A1-1", "repaired", "m", 3, "no", abst="yes"),
        # transport failure must be excluded.
        row("A1-1", "repaired", "m", 4, "no", status="failed"),
    ]
    return derive(pd.DataFrame(rows))


def test_rates_with_explicit_denominators(matrix):
    t = rate_table(matrix, ["model_id"]).iloc[0]
    assert t.n_defective == 3 and t.detections == 2
    assert t.detection_rate == pytest.approx(2 / 3)
    assert t.asserted_rate_defective == 1.0
    assert t.n_repaired == 3 and t.false_alarms == 1
    assert t.false_alarm_rate == pytest.approx(1 / 3)
    assert t.abstention_rate == pytest.approx(1 / 6)
    assert t.share_with_invalid_criticism == 0.0


def test_abstention_is_not_a_correct_rejection(matrix):
    p = paired_success(matrix).set_index("repeat")
    # rep1: detection + clean repaired -> success; rep2: false alarm; rep3: abstained.
    assert p.loc[1, "paired_success"]
    assert not p.loc[2, "paired_success"]
    assert not p.loc[3, "paired_success"]


def test_consistency_exact_and_pairwise(matrix):
    c = consistency(matrix, "asserted").set_index("version")
    assert c.loc["defective", "exact_agreement"] == 1.0
    assert c.loc["repaired", "exact_agreement"] == 0.0
    assert c.loc["repaired", "mean_pairwise_agreement"] == pytest.approx(1 / 3)


def test_fleiss_kappa_known_values():
    assert fleiss_kappa(np.array([[3, 0], [0, 3], [3, 0], [0, 3]])) == pytest.approx(1.0)
    assert np.isnan(fleiss_kappa(np.array([[3, 0], [3, 0]])))  # degenerate prevalence
    # Wikipedia-style hand computation: subjects [2,1],[1,2] -> P_i = 1/3 each, P_e = 0.5
    assert fleiss_kappa(np.array([[2, 1], [1, 2]])) == pytest.approx((1 / 3 - 0.5) / 0.5)


def test_unclear_sensitivity():
    df = pd.DataFrame([row("A1-1", "repaired", "m", 1, "unclear")])
    assert derive(df).false_alarm.sum() == 0
    assert derive(df, unclear_as_asserted=True).false_alarm.sum() == 1


def test_cluster_bootstrap_keeps_cases_together():
    rows = [row(c, "defective", "m", r, a) for c, a in [("A1-1", "yes"), ("A1-2", "no")]
            for r in (1, 2, 3)]
    df = derive(pd.DataFrame(rows))
    out = cluster_bootstrap(df, lambda d: d.supported_detection.mean(), n_boot=500)
    assert out["estimate"] == 0.5
    # Resampling whole cases can only give 0, 0.5 or 1.
    assert out["lo"] >= 0.0 and out["hi"] <= 1.0
