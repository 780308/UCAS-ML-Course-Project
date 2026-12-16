"""Score matched multiple-choice answers for three experimental arms."""

import re

_ARMS = ("A", "B", "C")
_CHOICE_LETTERS = {2: "AB", 4: "ABCD"}
_GOLD_FIELDS = {"id", "route", "choices", "answer", "input_sha256"}
_PREDICTION_FIELDS = {"id", "input_sha256", "prediction"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_choice(value: object, choices: int) -> bool:
    return isinstance(value, str) and len(value) == 1 and value in _CHOICE_LETTERS[choices]


def _index_gold(gold: list[dict]) -> dict[str, dict]:
    if not isinstance(gold, list) or not gold:
        raise ValueError("Gold must be a nonempty list.")

    indexed = {}
    for row in gold:
        if not isinstance(row, dict) or row.keys() != _GOLD_FIELDS:
            raise ValueError("Gold row fields do not match the schema.")
        item_id = row["id"]
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Gold IDs must be nonblank strings.")
        if item_id in indexed:
            raise ValueError("Gold contains a duplicate ID.")
        route = row["route"]
        if not isinstance(route, str) or not route.strip():
            raise ValueError("Gold routes must be nonblank strings.")
        choices = row["choices"]
        if type(choices) is not int or choices not in _CHOICE_LETTERS:
            raise ValueError("Gold choices must be the integer 2 or 4.")
        if not _is_choice(row["answer"], choices):
            raise ValueError("Gold answers must be applicable uppercase choice letters.")
        digest = row["input_sha256"]
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise ValueError("Gold input digests must be lowercase SHA-256 hex strings.")
        indexed[item_id] = row
    return indexed


def _normalize_predictions(
    rows: list[dict], gold_by_id: dict[str, dict], arm: str
) -> dict[str, str | None]:
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Predictions for arm {arm} must be a list.")

    answers = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != _PREDICTION_FIELDS:
            raise ValueError(f"Prediction row fields for arm {arm} do not match the schema.")
        item_id = row["id"]
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError(f"Prediction IDs for arm {arm} must be nonblank strings.")
        if item_id in answers:
            raise ValueError(f"Predictions for arm {arm} contain a duplicate ID.")
        if item_id not in gold_by_id:
            raise ValueError(f"Predictions for arm {arm} contain an unknown ID.")

        gold_row = gold_by_id[item_id]
        digest = row["input_sha256"]
        if not isinstance(digest, str) or digest != gold_row["input_sha256"]:
            raise ValueError(f"Prediction input digest for arm {arm} does not match gold.")
        raw = row["prediction"]
        if raw is not None and not isinstance(raw, str):
            raise ValueError(f"Predictions for arm {arm} must be strings or null.")
        answer = raw.strip() if raw is not None else None
        answers[item_id] = answer if _is_choice(answer, gold_row["choices"]) else None

    if len(answers) != len(gold_by_id):
        raise ValueError(f"Predictions for arm {arm} are missing gold IDs.")
    return answers


def _summarize(outcomes: list[tuple[str, dict[str, str | None]]]) -> dict:
    correct = dict.fromkeys(_ARMS, 0)
    invalid = dict.fromkeys(_ARMS, 0)
    improved = regressed = both_correct = both_wrong = 0

    for answer, predictions in outcomes:
        hits = {arm: predictions[arm] == answer for arm in _ARMS}
        for arm in _ARMS:
            correct[arm] += hits[arm]
            invalid[arm] += predictions[arm] is None
        improved += not hits["B"] and hits["C"]
        regressed += hits["B"] and not hits["C"]
        both_correct += hits["B"] and hits["C"]
        both_wrong += not hits["B"] and not hits["C"]

    n = len(outcomes)
    # Each arm uses the same questions, so the count difference gives the net paired gain.
    return {
        "n": n,
        "correct": correct,
        "invalid": invalid,
        "accuracy": {arm: correct[arm] / n for arm in _ARMS},
        "c_minus_b_pp": 100 * (improved - regressed) / n,
        "b_minus_a_pp": 100 * (correct["B"] - correct["A"]) / n,
        "c_minus_a_pp": 100 * (correct["C"] - correct["A"]) / n,
        "improved": improved,
        "regressed": regressed,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
    }


def score(gold: list[dict], predictions: dict[str, list[dict]]) -> dict:
    """Return question-weighted paired scores overall and for each route.

    A prediction must have the gold ID and input digest for its question.
    Invalid answer strings and null answers count as wrong. Malformed inputs
    and incomplete or mismatched arms raise ValueError.
    """
    gold_by_id = _index_gold(gold)
    if not isinstance(predictions, dict) or predictions.keys() != set(_ARMS):
        raise ValueError("Predictions must contain exactly arms A, B and C.")
    answers = {arm: _normalize_predictions(predictions[arm], gold_by_id, arm) for arm in _ARMS}

    overall = []
    by_route = {}
    for item_id, row in gold_by_id.items():
        outcome = (row["answer"], {arm: answers[arm][item_id] for arm in _ARMS})
        overall.append(outcome)
        by_route.setdefault(row["route"], []).append(outcome)

    return {
        "overall": _summarize(overall),
        "by_route": {route: _summarize(outcomes) for route, outcomes in by_route.items()},
    }
