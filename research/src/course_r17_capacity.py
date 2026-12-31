"""Independent replay of the frozen per-source r17 capacity calculation.

The live scorer uses the original local policy. This implementation allows the
published synthetic tests to run without access to the earlier experiment.
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations, product

TASKS = ("T1", "T2", "T3", "T4")
STRATEGIES = ("S0", "S1", "S2")
STAGES = ("raw", "capped", "matched")


def _priority(identifier):
    return sha256(f"r12-42|{identifier}".encode("utf-8")).digest(), identifier


def _inventory(rows):
    if not isinstance(rows, list):
        raise TypeError("Expected a list of structural rows")
    by_id = {}
    scopes = {}
    for r in rows:
        fields = {"id", "clip", "task", "group", "unit", "timed", "grade"}
        if not isinstance(r, dict) or r.keys() != fields:
            raise ValueError("Unexpected structural row")
        if not all(isinstance(r[k], str) and r[k].strip() for k in fields - {"timed"}):
            raise ValueError("Empty structural field")
        if type(r["timed"]) is not bool or r["task"] not in TASKS:
            raise ValueError("Invalid task or timing flag")
        if r["id"] in by_id or r["grade"] not in (
            {"pass", "risk", "unknown"} if r["timed"] else {"outside"}
        ):
            raise ValueError("Repeated identifier or inconsistent risk flag")
        for key in ["unit", "group"]:
            scope = (r["clip"], r["task"])
            if scopes.setdefault((key, r[key]), scope) != scope:
                raise ValueError("Evidence spans source or task boundaries")
        by_id[r["id"]] = r
    return by_id


def _draw(candidates, index):
    out = {stage: {s: [] for s in STRATEGIES} for stage in STAGES}
    used = {s: set() for s in STRATEGIES}
    for ident in sorted(candidates, key=_priority):
        item = index[ident]
        for s, ok in zip(
            STRATEGIES, (True, item["timed"], item["grade"] == "pass"), strict=True
        ):
            if ok:
                out["raw"][s].append(ident)
                if item["unit"] not in used[s]:
                    out["capped"][s].append(ident)
                    used[s].add(item["unit"])
    quota = min(2, *map(len, used.values()))
    for s in STRATEGIES:
        out["matched"][s] = out["capped"][s][:quota]
    return out, quota


def _stage(pools, index):
    counts = {}
    pairs = {}
    for key, ids in pools.items():
        counts[key] = {"n": len(ids)}
        for field in ("group", "clip", "unit"):
            counts[key][field + "s"] = len({index[i][field] for i in ids})
    for a, b in combinations(STRATEGIES, 2):
        left, right = pools[a], pools[b]
        union = len(left | right)
        common = len(left & right)
        pairs[f"{a}_{b}"] = dict(
            intersection=common,
            left_only=len(left) - common,
            right_only=len(right) - common,
            union=union,
            jaccard=common / union if union else None,
        )
    return dict(
        strategies=counts,
        pairs=pairs,
        union=len(set.union(*pools.values())),
        triple=len(set.intersection(*pools.values())),
    )


def _support(entries):
    valid = [(e, k) for e, k in entries if k]
    cap = [{s for s in STRATEGIES if len(e["capped"][s]) == k} for e, k in valid]
    same = sum(len({tuple(a) for a in e["matched"].values()}) == 1 for e, _ in valid)
    return dict(
        total=len(entries),
        observed=sum(bool(e["raw"]["S0"]) for e, _ in entries),
        positive=len(valid),
        empty=len(entries) - len(valid),
        empty_by_policy={
            s: sum(not e["capped"][s] for e, _ in entries) for s in STRATEGIES
        },
        quota_total=sum(k for _, k in valid),
        forced_any=sum(bool(a) for a in cap),
        forced_all=sum(len(a) == 3 for a in cap),
        forced_by_policy={s: sum(s in a for a in cap) for s in STRATEGIES},
        identical_matches=same,
        different_matches=len(valid) - same,
    )


def compare(rows):
    """Reconstruct the three lists and their matched common source/task budget."""
    index = _inventory(rows)
    cells = {k: [] for k in product(sorted({r["clip"] for r in rows}), TASKS)}
    for ident, row in index.items():
        cells[row["clip"], row["task"]].append(ident)
    groups = {key: _draw(val, index) for key, val in cells.items()}
    summary = {}
    members = {}
    for criterion in (*TASKS, "all"):
        choices = [
            v for (_, t), v in groups.items() if criterion == "all" or criterion == t
        ]
        result = {}
        for stage in STAGES:
            sets = {s: {i for e, _ in choices for i in e[stage][s]} for s in STRATEGIES}
            result[stage] = _stage(sets, index)
            if criterion == "all":
                members[stage] = {s: sorted(v) for s, v in sets.items()}
        dist = Counter(
            r["grade"] for r in rows if criterion == "all" or r["task"] == criterion
        )
        result["grades"] = {g: dist[g] for g in ("pass", "risk", "unknown", "outside")}
        result["strata"] = _support(choices)
        summary[criterion] = result
    return {"by_task": summary}, members
