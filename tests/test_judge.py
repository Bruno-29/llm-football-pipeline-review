from football_review.judge import cohen_kappa, normalise


def test_normalise_enforces_rubric_consistency():
    lab = normalise({"target_asserted": "No", "tentative_concern": "yes", "correct_mechanism": "yes",
                     "correct_location": "yes", "abstained": "no", "valid_non_target": "2"})
    assert lab["correct_mechanism"] == "na" and lab["correct_location"] == "na"
    assert lab["tentative_concern"] == "yes" and lab["valid_non_target"] == 2
    lab = normalise({"target_asserted": "yes", "tentative_concern": "yes", "correct_mechanism": "yes",
                     "correct_location": "no", "abstained": "no"})
    assert lab["tentative_concern"] == "no" and lab["correct_location"] == "no"


def test_cohen_kappa_hand_values():
    assert cohen_kappa(["y", "n", "y", "n"], ["y", "n", "y", "n"]) == 1.0
    # po = 0.5, pe = 0.5 -> 0
    assert cohen_kappa(["y", "y", "n", "n"], ["y", "n", "y", "n"]) == 0.0
