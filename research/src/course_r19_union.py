"""Optimize the original and independently approved reserve union."""

from collections import defaultdict
from collections.abc import Set
from itertools import combinations
from math import isfinite

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from course_r19_release import positive_answer
from course_r19_supply import connected, diversity, eligible, meaning, support_penalty, tie, unit


PROXY_FRAMES = (0, 64, 128, 192, 256, 320, 384, 449)


def _positive_distance(question):
    if question["task"] != "T1":
        return True
    raw = question.get("metadata", {}).get("value")
    return type(raw) in (int, float) and isfinite(raw) and raw > 0 and positive_answer(question)


def _motion_bracket(fact, question):
    frames = question.get("metadata", {}).get("frame_ids")
    if (
        not isinstance(frames, list) or len(frames) < 2
        or any(type(frame) is not int or not 0 <= frame <= 435 or frame % 15 for frame in frames)
        or frames != sorted(set(frames))
        or (frames[0], frames[-1]) != tuple(fact["interval"])
    ):
        return False
    first, last = frames[0], frames[-1]
    inside = sum(first <= frame <= last for frame in PROXY_FRAMES)
    right = next((frame for frame in PROXY_FRAMES if frame > last), None)
    return (
        inside == 1 and PROXY_FRAMES[0] < first and right is not None
        and (fact["pair"] == "boundary") == (right == PROXY_FRAMES[-1])
    )


def _reserve_admissible(fact, status, question):
    """Check independent approvals against the unchanged original evidence fields."""
    if (
        fact["held"] or status["held"] or status["decision"] not in {"K", "P"}
        or fact.get("prior") in {"U", "X", "C"} or fact["unknown"] is None or fact["unknown"]
    ):
        return False
    risks = set(fact["risk"])
    task = fact["task"]
    if task == "T1":
        return (
            "small_mask" in risks and not risks - {"small_mask", "edge", "depth_tail"}
            and fact.get("distance", {}).get("stable") is True
        )
    if task == "T2":
        return bool(risks & {"small_mask", "mask_overlap"}) and not risks - {
            "small_mask", "mask_overlap", "edge",
        }
    if task == "T3":
        return (
            fact["pair"] in {"interrupted", "boundary"} and not risks - {"edge"}
            and not fact["timed"] and _motion_bracket(fact, question)
        )
    return False


def _admit(facts, levels, questions, blocked_units, blocked_groups, reserve):
    if set(facts) != set(levels) or set(facts) != set(questions):
        raise ValueError("Invalid source ledger")
    if not isinstance(reserve, Set) or not reserve <= facts.keys():
        raise ValueError("Reserve must be a set of approved ledger IDs")
    ids = []
    for identifier in sorted(facts, key=tie):
        fact, status, question = facts[identifier], levels[identifier], questions[identifier]
        if not fact["id"] == question["id"] == identifier or fact["task"] != question["task"]:
            raise ValueError("Broken parent join")
        protected = unit(fact) in blocked_units or connected(fact) in blocked_groups
        valid = not protected and _positive_distance(question)
        if identifier in reserve:
            if not valid or not _reserve_admissible(fact, status, question):
                raise ValueError("Approved reserve ID fails a registered admission check")
            ids.append(identifier)
        elif valid and eligible(fact, status):
            ids.append(identifier)
    return ids


def _groups(ids, facts, questions):
    units, queries, texts, relations = (defaultdict(list) for _ in range(4))
    for index, identifier in enumerate(ids):
        fact, question = facts[identifier], questions[identifier]
        semantic = meaning(fact)
        text = question["video_path"], " ".join(question["question"].casefold().split())
        units[unit(fact)].append(index)
        queries[semantic].append(index)
        texts[text].append(index)
        if fact["task"] == "T3":
            relations[semantic[:-1]].append(index)
    conflicts = [tuple(group) for group in (*queries.values(), *texts.values()) if len(group) > 1]
    for group in relations.values():
        for left, right in combinations(group, 2):
            if diversity(facts[ids[left]]["interval"], facts[ids[right]]["interval"]) >= 0.8:
                conflicts.append((left, right))
    return units, conflicts


class _BinaryModel:
    """Build sparse MILP constraints and verify all integer solutions."""

    def __init__(self, size):
        self.size = size
        self.rows = []

    def limit(self, indices, lower, upper, unit_flag=None):
        self.rows.append((tuple(indices), lower, upper, unit_flag))

    def solve(self, cost):
        row_indices, columns, values, lower, upper = [], [], [], [], []
        for index, (parts, lo, hi, flag) in enumerate(self.rows):
            row_indices.extend([index] * len(parts))
            columns.extend(parts)
            values.extend([1] * len(parts))
            if flag is not None:
                row_indices.append(index)
                columns.append(flag)
                values.append(-1)
            lower.append(lo)
            upper.append(hi)
        indices = np.asarray(row_indices, dtype=np.int32), np.asarray(columns, dtype=np.int32)
        matrix = coo_array((np.asarray(values, dtype=float), indices),
                           shape=(len(self.rows), self.size)).tocsc()
        result = milp(
            np.asarray(cost, dtype=float), integrality=np.ones(self.size, dtype=int),
            bounds=Bounds(0, 1), constraints=LinearConstraint(matrix, lower, upper),
            options={"mip_rel_gap": 0},
        )
        if (
            not result.success or result.status != 0 or result.x is None
            or getattr(result, "mip_gap", None) is None or not 0 <= result.mip_gap <= 1e-9
            or not np.isfinite(result.x).all()
            or np.max(np.abs(result.x - np.rint(result.x))) > 1e-7
        ):
            raise ValueError("No certified integral optimum for the registered union")
        chosen = np.rint(result.x).astype(int)
        if np.any(chosen < 0) or np.any(chosen > 1):
            raise ValueError("Solver returned a decision outside the binary bounds")
        for parts, lo, hi, flag in self.rows:
            count = sum(chosen[i] for i in parts) - (0 if flag is None else chosen[flag])
            if not lo <= count <= hi:
                raise ValueError("Rounded decisions violate a registered constraint")
        return chosen


def capacity(facts, levels, questions, blocked_units, blocked_groups, supported, reserve):
    """Return the certified maximum feasible union count before an exact freeze."""
    ids = _admit(facts, levels, questions, blocked_units, blocked_groups, reserve)
    if not ids:
        return 0
    _, conflicts = _groups(ids, facts, questions)
    model = _BinaryModel(len(ids))
    for group in conflicts:
        model.limit(group, 0, 1)
    return int(model.solve(-np.ones(len(ids))).sum())


def optimize(facts, levels, questions, blocked_units, blocked_groups, supported, reserve, n=1000):
    """Minimize reserve use, maximize distinct units and apply the original costs."""
    if type(n) is not int or n < 1:
        raise ValueError("Expected a positive integer training budget")
    ids = _admit(facts, levels, questions, blocked_units, blocked_groups, reserve)
    num = len(ids)
    if num < n:
        raise ValueError("Insufficient eligible questions")
    units, conflicts = _groups(ids, facts, questions)
    total = num + len(units)
    model = _BinaryModel(total)
    model.limit(range(num), n, n)
    for group in conflicts:
        model.limit(group, 0, 1)
    for index, group in enumerate(units.values(), num):
        model.limit(group, 0, len(group), index)

    reserve_indices = [i for i, identifier in enumerate(ids) if identifier in reserve]
    reserve_count = 0
    if reserve_indices:
        cost = np.zeros(total)
        cost[reserve_indices] = 1
        reserve_count = int(model.solve(cost)[reserve_indices].sum())
        model.limit(reserve_indices, reserve_count, reserve_count)

    optimum = model.solve([0] * num + [-1] * len(units))
    coverage = int(optimum[num:].sum())
    model.limit(range(num, total), coverage, coverage)

    old_u = {unit(facts[k]) for k in facts if levels[k]["decision"] == "U"}
    costs = [
        (-100000 if k in supported else 0) + 20 * (unit(facts[k]) in old_u)
        + support_penalty(facts[k]) + (i / num) / (n + 1)
        for i, k in enumerate(ids)
    ]
    selected = model.solve(costs + [0] * len(units))
    keys = {k for i, k in enumerate(ids) if selected[i]}
    if len(keys) != n or len(keys & reserve) != reserve_count or len({unit(facts[k]) for k in keys}) != coverage:
        raise ValueError("Selected union failed exact-budget or coverage accounting")
    return sorted(keys, key=lambda k: tie("order|" + k))
