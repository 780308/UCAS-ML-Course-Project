"""Inspect the numeric answer consumed by the trainer before admission."""

from decimal import Decimal, InvalidOperation

from course_r19_supply import connected, eligible, unit


def positive_answer(q):
    if q["task"] != "T1":
        return True
    try:
        value = Decimal(q["answer"])
    except (TypeError, ValueError, InvalidOperation):
        return False
    return value.is_finite() and value > 0


def precision_holds(facts, states, questions, blocked, groups):
    return {connected(f) for k, f in facts.items()
            if unit(f) not in blocked and connected(f) not in groups and eligible(f, states[k])
            and not positive_answer(questions[k])}


def validate_numeric(rows):
    if any(not positive_answer(q) for q in rows):
        raise ValueError("Invalid distance after serialization")
