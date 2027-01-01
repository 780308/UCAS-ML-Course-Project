"""Solve a fixed weak-supervision budget without relaxing admission or window rules."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from course_r19_supply import connected, diversity, eligible, meaning, support_penalty, tie, unit


def optimize(facts, levels, questions, blocked_units, blocked_groups, supported, n=1000):
    if set(facts) != set(levels) or set(questions) != set(facts) or n < 1:
        raise ValueError("Invalid source ledger")
    ids = []
    units, relations, queries, texts = (defaultdict(list) for _ in range(4))
    old_u = {unit(facts[k]) for k in facts if levels[k]["decision"] == "U"}
    for k in sorted(facts, key=tie):
        f, q = facts[k], questions[k]
        if f["id"] != q["id"] or k != f["id"] or f["task"] != q["task"]:
            raise ValueError("Broken parent join")
        if not eligible(f, levels[k]) or unit(f) in blocked_units or connected(f) in blocked_groups:
            continue
        i = len(ids)
        ids.append(k)
        units[unit(f)].append(i)
        queries[meaning(f)].append(i)
        texts[q["video_path"], " ".join(q["question"].casefold().split())].append(i)
        if f["task"] == "T3":
            relations[meaning(f)[:-1]].append(i)
    if len(ids) < n:
        raise ValueError("Insufficient eligible questions")
    num = len(ids)
    total = num + len(units)
    a, b, value, lo, hi = [], [], [], [], []

    def limit(idx, minimum, maximum, flag=None):
        for i in idx:
            a.append(len(lo))
            b.append(i)
            value.append(1.)
        if flag is not None:
            a.append(len(lo))
            b.append(flag)
            value.append(-1.)
        lo.append(minimum)
        hi.append(maximum)

    limit(range(num), n, n)
    for group in [*queries.values(), *texts.values()]:
        if len(group) > 1:
            limit(group, 0, 1)
    for group in relations.values():
        for i, j in combinations(group, 2):
            if diversity(facts[ids[i]]["interval"], facts[ids[j]]["interval"]) >= 0.8:
                limit((i, j), 0, 1)
    for j, group in enumerate(units.values()):
        limit(group, 0, len(group), num + j)
    # Solve distinct-unit coverage to optimality, then fix it. Within the
    # optimum, retain checked items and minimize unsupported exposure.
    def solve(cost):
        matrix = coo_array((np.array(value), (a, b)), shape=(len(lo), total)).tocsc()
        out = milp(np.asarray(cost), integrality=np.ones(total), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(matrix, lo, hi), options={"mip_rel_gap": 0})
        if not out.success or out.mip_gap > 1e-9 or np.max(np.abs(out.x - np.rint(out.x))) > 1e-7:
            raise ValueError("No certified solution at the requested exact budget")
        return np.rint(out.x).astype(int)

    optimum = solve([0.] * num + [-1.] * len(units))
    count = int(optimum[num:].sum())
    limit(range(num, total), count, count)
    costs = [(-100000 if k in supported else 0) + 20 * (unit(facts[k]) in old_u)
             + support_penalty(facts[k]) + (i / num) / (n + 1)
             for i, k in enumerate(ids)]
    chosen = solve(costs + [0.] * len(units))
    keys = [k for k, flag in zip(ids, chosen[:num], strict=True) if flag]
    if (len(keys) != n or len({unit(facts[k]) for k in keys}) != count
            or any(sum(chosen[i] for i in g) > 1 for g in [*queries.values(), *texts.values()])):
        raise ValueError("Solver result failed independent accounting")
    for group in relations.values():
        for i, j in combinations([i for i in group if chosen[i]], 2):
            if diversity(facts[ids[i]]["interval"], facts[ids[j]]["interval"]) >= 0.8:
                raise ValueError("Residual motion conflict")
    return sorted(keys, key=lambda k: tie("order|" + k))
