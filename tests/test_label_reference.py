"""Known-answer tests for the reference VAEP labels.

Expected values below are written by hand from the label definition, not
computed by the function under test.

Definition used by the study (horizon k = window length):
  scores(i)   = team of action i scores a goal in actions i .. i+k-1 of the SAME match
  concedes(i) = team of action i concedes a goal in actions i .. i+k-1 of the SAME match
A goal for team T is a successful shot by T or an own goal by T's opponent.
An own goal is any action with result 'owngoal' (StatsBomb own goals arrive in
SPADL as type 'bad_touch', not 'shot').
"""

import pandas as pd
import pytest

from football_review.labels import reference_labels

A, B, C, D = 100, 200, 300, 400


def fx(rows, game_id=1):
    """rows: list of (team_id, type_name, result_name)."""
    df = pd.DataFrame(rows, columns=["team_id", "type_name", "result_name"])
    df["game_id"] = game_id
    return df


def test_ordinary_goal_both_perspectives():
    acts = fx([(A, "pass", "success"), (B, "tackle", "success"),
               (A, "shot", "success")])
    lab = reference_labels(acts, k=10)
    assert lab["scores"].tolist() == [True, False, True]
    assert lab["concedes"].tolist() == [False, True, False]


def test_own_goal_by_a_benefits_b():
    # A's player puts the ball into A's own net: B scores, A concedes.
    acts = fx([(A, "pass", "success"), (B, "cross", "success"),
               (A, "bad_touch", "owngoal")])
    lab = reference_labels(acts, k=10)
    assert lab["scores"].tolist() == [False, True, False]
    assert lab["concedes"].tolist() == [True, False, True]


def test_own_goal_by_b_benefits_a():
    acts = fx([(B, "pass", "success"), (A, "cross", "success"),
               (B, "bad_touch", "owngoal")])
    lab = reference_labels(acts, k=10)
    assert lab["scores"].tolist() == [False, True, False]
    assert lab["concedes"].tolist() == [True, False, True]


def test_no_future_goal():
    acts = fx([(A, "pass", "success"), (B, "shot", "fail"), (A, "clearance", "success")])
    lab = reference_labels(acts, k=10)
    assert not lab["scores"].any() and not lab["concedes"].any()


def test_horizon_boundary_exactly_at_and_just_outside():
    # k=3 -> window of action i covers i, i+1, i+2.
    # Goal at index 3. Index 1 sees it at offset 2 (inside); index 0 at offset 3 (outside).
    acts = fx([(A, "pass", "success"), (A, "pass", "success"),
               (A, "dribble", "success"), (A, "shot", "success")])
    lab = reference_labels(acts, k=3)
    assert lab["scores"].tolist() == [False, True, True, True]


def test_match_boundary_is_respected():
    # Match 1 has no goal; match 2 has a goal by C at its second action.
    # Team ids are reused across matches (A plays C's role) to show that
    # boundary isolation does not rely on different team ids.
    g1 = fx([(A, "pass", "success"), (B, "pass", "success"), (A, "pass", "success")], game_id=1)
    g2 = fx([(B, "pass", "success"), (A, "shot", "success")], game_id=2)
    lab = reference_labels(pd.concat([g1, g2], ignore_index=True), k=10)
    assert lab["scores"].tolist() == [False, False, False, False, True]
    assert lab["concedes"].tolist() == [False, False, False, True, False]


def test_rejects_unordered_or_missing_columns():
    with pytest.raises(ValueError):
        reference_labels(pd.DataFrame({"team_id": [A]}), k=3)
