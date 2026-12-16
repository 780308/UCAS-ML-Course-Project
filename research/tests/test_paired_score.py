"""Exercise paired scoring with synthetic multiple-choice answers."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paired_score import score


@pytest.fixture
def scored_inputs():
    rows = [
        ("route-large", 2, "A", ("B", "A\n", "B")),
        ("route-large", 4, "D", ("D", None, " D\t")),
        ("route-large", 4, "C", (" C.", "C", "C")),
        ("route-large", 2, "B", ("b", "C", " ")),
        ("route-small", 2, "A", ("A", "B", "A")),
    ]
    gold = []
    predictions = {"A": [], "B": [], "C": []}
    for index, (route, choices, answer, arm_answers) in enumerate(rows):
        item_id = f"synthetic-{index}"
        digest = hashlib.sha256(item_id.encode()).hexdigest()
        shared = {"id": item_id, "input_sha256": digest}
        gold.append({**shared, "route": route, "choices": choices, "answer": answer})
        for arm, prediction in zip(predictions, arm_answers, strict=True):
            predictions[arm].append({**shared, "prediction": prediction})
    return gold, predictions


def test_scores_all_questions_and_routes_with_reordered_predictions(scored_inputs):
    gold, predictions = scored_inputs
    predictions["A"].reverse()
    predictions["B"] = predictions["B"][2:] + predictions["B"][:2]
    result = score(gold, predictions)

    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == {
        "overall": {
            "n": 5,
            "correct": {"A": 2, "B": 2, "C": 3},
            "invalid": {"A": 2, "B": 2, "C": 1},
            "accuracy": {"A": 0.4, "B": 0.4, "C": 0.6},
            "c_minus_b_pp": 20.0,
            "b_minus_a_pp": 0.0,
            "c_minus_a_pp": 20.0,
            "improved": 2,
            "regressed": 1,
            "both_correct": 1,
            "both_wrong": 1,
        },
        "by_route": {
            "route-large": {
                "n": 4,
                "correct": {"A": 1, "B": 2, "C": 2},
                "invalid": {"A": 2, "B": 2, "C": 1},
                "accuracy": {"A": 0.25, "B": 0.5, "C": 0.5},
                "c_minus_b_pp": 0.0,
                "b_minus_a_pp": 25.0,
                "c_minus_a_pp": 25.0,
                "improved": 1,
                "regressed": 1,
                "both_correct": 1,
                "both_wrong": 1,
            },
            "route-small": {
                "n": 1,
                "correct": {"A": 1, "B": 0, "C": 1},
                "invalid": {"A": 0, "B": 0, "C": 0},
                "accuracy": {"A": 1.0, "B": 0.0, "C": 1.0},
                "c_minus_b_pp": 100.0,
                "b_minus_a_pp": -100.0,
                "c_minus_a_pp": 0.0,
                "improved": 1,
                "regressed": 0,
                "both_correct": 0,
                "both_wrong": 0,
            },
        },
    }


@pytest.mark.parametrize("raw", ["", "a", "Ａ", "AB", "A B", "A.", "Answer: A", "C", None])
def test_unparseable_outputs_count_as_wrong_without_rewriting(scored_inputs, raw):
    gold, predictions = scored_inputs
    gold = gold[:1]
    predictions = {arm: rows[:1] for arm, rows in predictions.items()}
    predictions["C"][0]["prediction"] = raw

    overall = score(gold, predictions)["overall"]

    assert overall["invalid"]["C"] == 1
    assert overall["correct"]["C"] == 0
    assert overall["regressed"] == 1
    assert overall["c_minus_b_pp"] == -100.0


@pytest.mark.parametrize("gold", [[], None, {}])
def test_rejects_empty_or_nonlist_gold(gold):
    with pytest.raises(ValueError, match="nonempty list"):
        score(gold, {})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("id", " \t", "IDs"),
        ("route", "\n", "routes"),
        ("route", 1, "routes"),
        ("choices", 3, "choices"),
        ("choices", 2.0, "choices"),
        ("choices", True, "choices"),
        ("answer", "C", "answers"),
        ("answer", " A ", "answers"),
        ("answer", None, "answers"),
        ("input_sha256", "A" * 64, "digests"),
        ("input_sha256", "a" * 64 + "\n", "digests"),
        ("extra", "synthetic-extra", "fields"),
    ],
)
def test_rejects_invalid_gold(scored_inputs, field, value, message):
    gold, predictions = scored_inputs
    gold[0][field] = value
    with pytest.raises(ValueError, match=message):
        score(gold, predictions)


def test_rejects_duplicate_gold_id(scored_inputs):
    gold, predictions = scored_inputs
    gold.append(gold[0].copy())
    with pytest.raises(ValueError, match="duplicate ID"):
        score(gold, predictions)


@pytest.mark.parametrize("predictions", [None, [], {}, {"A": [], "B": [], "C": [], "D": []}])
def test_rejects_wrong_arm_set(scored_inputs, predictions):
    gold, _ = scored_inputs
    with pytest.raises(ValueError, match="exactly arms"):
        score(gold, predictions)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("id", "", "IDs"),
        ("id", 1, "IDs"),
        ("id", "synthetic-unknown", "unknown ID"),
        ("input_sha256", "0" * 64, "digest"),
        ("input_sha256", None, "digest"),
        ("prediction", ["A"], "strings or null"),
        ("extra", "synthetic-extra", "fields"),
    ],
)
def test_rejects_malformed_prediction_rows(scored_inputs, field, value, message):
    gold, predictions = scored_inputs
    predictions["A"][0][field] = value
    with pytest.raises(ValueError, match=message) as raised:
        score(gold, predictions)
    if isinstance(value, str) and value:
        assert value not in str(raised.value)


def test_rejects_duplicate_prediction_id(scored_inputs):
    gold, predictions = scored_inputs
    predictions["C"][-1] = predictions["C"][0].copy()
    with pytest.raises(ValueError, match="duplicate ID"):
        score(gold, predictions)


def test_rejects_missing_prediction(scored_inputs):
    gold, predictions = scored_inputs
    predictions["B"].pop()
    with pytest.raises(ValueError, match="missing gold IDs"):
        score(gold, predictions)


def test_rejects_missing_prediction_field(scored_inputs):
    gold, predictions = scored_inputs
    predictions["C"][0].pop("prediction")
    with pytest.raises(ValueError, match="fields"):
        score(gold, predictions)


def test_rejects_nonlist_arm(scored_inputs):
    gold, predictions = scored_inputs
    predictions["A"] = tuple(predictions["A"])
    with pytest.raises(ValueError, match="must be a list"):
        score(gold, predictions)
