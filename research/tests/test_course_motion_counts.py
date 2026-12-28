"""Synthetic tests for agreement under repeated evidence and missing directions."""

import pytest

from research.src.course_motion_counts import comparison_units, endpoint_test, prediction_status


def test_preserve_heterogeneity_and_partial_abstentions():
    data = [
        (1, "left", "left"), (1, "right", "left"),
        (2, "forward", "forward"), (2, "backward", "backward"),
        (3, "left", None), (4, "right", "left"),
        (5, "left", None), (5, "right", "right"), (5, "right", "left"),
    ]
    assert comparison_units(reversed(data)) == dict(
        rows=9, matches=4, mismatches=3, abstentions=2, units=5,
        all_match=1, all_miss=1, all_abstain=1, partial_abstain=1, mixed=1,
        human_conflicts=3, direction_conflicts=2, both_match_and_miss=2,
    )
    assert comparison_units([])["units"] == 0
    with pytest.raises(ValueError):
        comparison_units([(0, None, "forward")])


def test_two_valid_directions_are_separate_from_response_agreement():
    result = endpoint_test("forward", "left", "backward", "left")
    assert result["distinct_valid"] and not result["both_match"]
    assert not result["first_match"] and result["second_match"]
    stable = endpoint_test("left", "left", "left", "left")
    assert not stable["distinct_valid"] and stable["both_match"]


def test_no_option_and_missing_evidence_are_distinct():
    invalid = endpoint_test("no_option", "left", "right", "left")
    assert invalid["both_conclusive"] and not invalid["both_valid"]
    assert invalid["distinct_valid"] is False and invalid["both_match"] is None
    missing = endpoint_test("right", None, "right", "left")
    assert missing["distinct_valid"] is None and missing["first_match"]
    assert missing["second_match"] is None and not missing["both_conclusive"]
    with pytest.raises(ValueError):
        endpoint_test("unknown", "right", "left", "right")


def test_existential_prediction():
    assert prediction_status([None, True, False]) == "supported"
    assert prediction_status([None, False]) == "unresolved"
    assert prediction_status([False] * 4) == "refuted"
    for invalid in ([], [0], ["false"]):
        with pytest.raises(ValueError):
            prediction_status(invalid)
