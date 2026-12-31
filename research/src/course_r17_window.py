"""Immutable split, batch and time accounting for the paired study and production."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

HOURS = 6
GROUPS = 5
MINIMAL_FREE = 64 * (1024 ** 3)


def require(value, why):
    if not value:
        raise ValueError(why)


def pin(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def parse(text):
    t = datetime.fromisoformat(text.strip())
    require(t.utcoffset() is not None, "Require a timezone")
    return t.timestamp()


def active_seconds(intervals):
    """Count parallel intervals exactly once. Supply no idle gaps as work."""
    rows = sorted((parse(x), parse(y)) for x, y in intervals)
    last = None
    total = 0.0
    for start, end in rows:
        require(end >= start, "Backwards activity")
        total += max(0, end - (start if last is None else max(last, start)))
        last = max(end, last if last is not None else end)
    return total


def active_clock(start, now, gaps=()):
    a, b = parse(start), parse(now)
    gaps = list(gaps)
    require(a <= b and all(a <= parse(x) <= parse(y) <= b for x, y in gaps),
            "Inconsistent pause")
    return b - a - active_seconds(gaps)


def may_open(seconds, *, pending, previous_pass, paused=False):
    return 0 <= seconds < HOURS * 3600 and not pending and previous_pass and not paused


def may_run(slot, slots, *, closed, first_approved, already_started, blocked=False):
    """Starting an admitted batch and finishing its workers are distinct decisions."""
    return (type(slot) is int and slot in slots and not closed and not already_started
            and not blocked and (slot == 1 or first_approved))


def verify_scope(row, excluded):
    require(re.fullmatch(r"clips/[a-z_]+_[0-9]{3}\.mp4", row["member"])
            and "istanbul" not in row["member"].casefold()
            and re.fullmatch(r"[a-f0-9]{64}", row["sha256"])
            and row["sha256"] not in excluded
            and row["decision"] == "related_candidate" and not row["protections"]
            and row["course_use"] == "internal_coursework"
            and row["contact"] == "outside_controlled_prior_exposure_scope"
            and type(row["source_order"]) is int and 25 < row["source_order"] <= 100,
            "Uncleared candidate")


def plan(frozen, excluded, new_conflicts=()):
    """Separate the 6 + 5 registered positions from the remaining ordered 62."""
    ledger = frozen["ledger"]
    require(frozen["selection_scope"] == "related_internal_training_side_only"
            and frozen["seed"] == 42 and len(ledger) == 160
            and len({r["member"] for r in ledger}) == 160
            and len({r["sha256"] for r in ledger}) == 160,
            "Wrong intake")
    pool = sorted((r for r in ledger if r["decision"] == "related_candidate"),
                  key=lambda x: x["source_order"])
    require(len(pool) == len({r["source_order"] for r in pool}) == 73,
            "Wrong supply")
    for row in pool:
        verify_scope(row, excluded)
    frozen_arms = {}
    selected = set()
    for name, size in (("method", 6), ("pilot", 5)):
        arm = frozen[name]
        require(len(arm) == size and len({r["group"] for r in arm}) == GROUPS
                and [r["ordinal"] for r in arm] == list(range(1, size + 1)),
                "Incorrect frozen arm")
        rows = [{k: v for k, v in r.items() if k not in ("ordinal", "work")} for r in arm]
        require(all(r in pool for r in rows), "Altered registered member")
        selected.update(r["sha256"] for r in rows)
        frozen_arms[name] = rows
    require(len(selected) == 11 and frozen_arms["method"] == pool[:6],
            "Conflicting reserved positions")
    pilot = {}
    for row in pool[6:]:
        pilot.setdefault(row["group"], row)
    require(list(pilot.values()) == frozen_arms["pilot"], "Incorrect prior pilot")
    conflicts = set(new_conflicts)
    require(conflicts <= {r["sha256"] for r in pool}, "Unmatched conflict")
    rest = [r for r in pool if r["sha256"] not in selected]
    schedule = {}
    for name, rows in (("method", frozen_arms["method"]), ("production", rest)):
        schedule[name] = [
            {"slot": i, "batch": 1 if name == "method" else (i - 1) // 5 + 1,
             "scope": name, "blocked": r["sha256"] in conflicts,
             "item": {**r, "ordinal": i, "work": "001_" + Path(r["member"]).name}}
            for i, r in enumerate(rows, 1)]
    require(len(schedule["production"]) == 62, "Wrong production supply")
    return schedule


def batch(schedule, scope, number):
    require(type(number) is int and scope in {"method", "production"}, "Unknown batch")
    rows = [r for r in schedule[scope] if r["batch"] == number]
    require(len(rows) == (6 if scope == "method" else 2 if number == 13 else 5),
            "Incomplete batch")
    return rows


def outcome(manifest, summary, status, train_file):
    """A nonzero teacher process is accepted only for a verified empty dataset."""
    empty = manifest["samples"] == 0
    complete = "empty_dataset" if empty else "completed"
    require(summary["status"] == complete
            and (status == (1 if empty else 0))
            and (empty == (not train_file)),
            "Invalid teacher process status or registration")
    valid = sum(v["valid"] for v in manifest["tasks"].values())
    require(0 <= manifest["samples"] <= valid, "Invalid sample count")
    return "true_zero" if valid == 0 else "sampled_out" if empty else "completed"
