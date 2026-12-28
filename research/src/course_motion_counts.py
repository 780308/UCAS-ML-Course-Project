"""Count paired motion judgments without voting across overlapping windows."""

from collections import Counter, defaultdict


DIRECTIONS = frozenset(("forward", "backward", "left", "right"))


def comparison_units(rows):
    """Summarize (unit key, human choice, diagnostic choice or None) triples.

    A partially abstaining unit takes precedence over all other unit outcomes.
    Choice conflict and mixtures of agreement and disagreement are separate flags.
    The caller is responsible for supplying unique items and the correct units.
    """
    units = defaultdict(list)
    outcomes = Counter()
    for unit, human, prediction in rows:
        if human not in DIRECTIONS or (prediction is not None and prediction not in DIRECTIONS):
            raise ValueError("Expected a human direction and a direction or abstention")
        kind = "abstain" if prediction is None else ("match" if human == prediction else "miss")
        units[unit].append((human, prediction, kind))
        outcomes[kind] += 1

    summary = Counter()
    for members in units.values():
        states = {kind for _, _, kind in members}
        summary["human_conflicts"] += len({h for h, _, _ in members}) > 1
        summary["direction_conflicts"] += len({p for _, p, _ in members if p is not None}) > 1
        summary["both_match_and_miss"] += {"match", "miss"} <= states
        if len(states) == 1:
            summary["all_" + next(iter(states))] += 1
        elif "abstain" in states:
            summary["partial_abstain"] += 1
        else:
            summary["mixed"] += 1
    columns = ("all_match", "all_miss", "all_abstain", "partial_abstain", "mixed",
               "human_conflicts", "direction_conflicts", "both_match_and_miss")
    return dict(rows=sum(outcomes.values()), matches=outcomes["match"], mismatches=outcomes["miss"],
                abstentions=outcomes["abstain"], units=len(units),
                **{k: summary[k] for k in columns})


def endpoint_test(first, second, human_first, human_second):
    """Evaluate two intervals with shared start axes against the two original choices.

    A verdict is a direction, 'no_option' for a conclusive invalid choice set,
    or None for insufficient evidence. A conclusive invalid set cannot establish
    two valid directions. Unknown evidence must remain unresolved.
    """
    if human_first not in DIRECTIONS or human_second not in DIRECTIONS:
        raise ValueError("Both original responses must be concrete")
    allowed = DIRECTIONS | {"no_option", None}
    if first not in allowed or second not in allowed:
        raise ValueError("Invalid visual verdict")
    conclusive = first is not None and second is not None
    valid = first in DIRECTIONS and second in DIRECTIONS
    return dict(
        both_conclusive=conclusive,
        both_valid=valid,
        distinct_valid=(valid and first != second) if conclusive else None,
        first_match=(first == human_first) if first in DIRECTIONS else None,
        second_match=(second == human_second) if second in DIRECTIONS else None,
        both_match=(first == human_first and second == human_second) if valid else None,
    )


def prediction_status(results):
    """A missing contrast cannot refute the registered existential prediction."""
    results = list(results)
    if not results or any(x is not None and type(x) is not bool for x in results):
        raise ValueError("Supply a nonempty sequence of Boolean or unknown contrasts")
    if any(results):
        return "supported"
    return "unresolved" if None in results else "refuted"
