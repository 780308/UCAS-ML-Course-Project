"""Reconcile public course-r18 counts without opening a single question, answer or video."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from course_r18_lots import TASKS, TIERS

RATINGS = ("K", "C", "X", "U", "P")
COUNTS = ("raw", "time_pass", "old_S2", "units", "evidence_groups", "reviewed",
          "prior_reviewed", "new_reviewed", *RATINGS, "preaudit", "screened_before_lot", *TIERS)
REASONS = ("isolated", "held", "prior_unresolved_or_defect", "outside", "unknown",
           "geometric_or_mask_risk", "distance_unstable", "unconfirmed_span",
           "same_semantics", "reused_unit", "similar_motion", "pending_audit")
WAVES = ((1, 15), (16, 20), (21, 30), (31, 40), (41, 50), (51, 62))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_values(row, fields):
    require(all(str(row[k]).isascii() and str(row[k]).isdecimal() for k in fields),
            "A nonnegative count is required")
    return {k: int(row[k]) for k in fields}


def check_row(row):
    """A failed launch contributes no measured counts. A completed empty input contributes zeros."""
    status = row["status"]
    require(status in ("completed", "zero", "isolated", "failed"), "Unexpected status")
    if status == "failed":
        require(all(row[k] == "" for k in COUNTS), "Failure was given a measured count")
        return None
    c = checked_values(row, COUNTS)
    n = c["raw"]
    require(c["units"] <= n and c["evidence_groups"] <= n, "Evidence exceeds input")
    require(not n or min(c["units"], c["evidence_groups"]) > 0, "Missing evidence inventory")
    require(c["preaudit"] <= min(c["units"], c["time_pass"]), "Repeated evidence in selection")
    require(c["screened_before_lot"] <= c["preaudit"] <= n, "Invalid admission")
    require(c["old_S2"] <= c["time_pass"] <= n, "Invalid historical timing counts")
    require(sum(c[x] for x in RATINGS) == n == sum(c[x] for x in TIERS), "Nonexclusive partition")
    require(c["Gold"] <= c["K"] and c["Silver"] <= min(c["P"], c["screened_before_lot"]),
            "Missing quality support")
    require(c["Rejected"] >= c["X"] + c["C"], "Uncontained defect")
    require(c["prior_reviewed"] + c["new_reviewed"] == c["reviewed"] == n - c["P"],
            "Inconsistent adjudication coverage")
    if status == "isolated":
        require(c["preaudit"] == 0 and c["Rejected"] == n, "An isolated batch leaked")
    if status == "zero":
        require(n == 0, "Nonempty true zero")
    return c


def total(rows):
    counts = Counter({k: 0 for k in COUNTS})
    for values in rows:
        if values is not None:
            counts.update(values)
    return dict(counts)


def crosscheck(grid, positions, losses, end=62):
    """Recompute task, wave and cumulative counts. Groups and units are source and task scoped."""
    require(end in {hi for _, hi in WAVES}, "Partial wave")
    require(len(grid) == 4 * end and len(positions) == end == len(losses) // 4
            and len(grid) == len(losses), "Incomplete inventory")
    checked = {}
    status = Counter()
    loss_totals = Counter({k: 0 for k in REASONS})
    for j, pos in enumerate(positions, 1):
        name = f"P{j:02}"
        require(pos["position"] == name and pos["task"] == "All", "Unexpected position")
        status[pos["status"]] += 1
        for k, task in enumerate(TASKS):
            i = 4 * (j - 1) + k
            row, loss = grid[i], losses[i]
            for record in (row, loss):
                require((record["position"], record["task"], record["status"])
                        == (name, task, pos["status"]), "Missing or reordered row")
            counts = check_row(row)
            checked[(j, task)] = counts
            if counts is None:
                require(all(loss[f] == "" for f in REASONS), "Attributed loss to failure")
                continue
            reasons = checked_values(loss, REASONS)
            require(sum(reasons.values()) == counts["raw"] and
                    reasons["pending_audit"] == counts["preaudit"], "Unreconciled first cause")
            require(reasons["isolated"] == (counts["raw"] if pos["status"] == "isolated" else 0),
                    "Containment count changed")
            loss_totals.update(reasons)
        values = check_row(pos)
        if values is not None:
            require(values == total(checked[j, t] for t in TASKS), "Task counts do not add up")
            if pos["status"] == "completed":
                require(values["raw"] > 0, "Empty production labeled nonempty")
    out = {"positions": dict(status), "losses": dict(loss_totals)}
    for key, lo, hi in [("all", 1, end), ("new", 16, end)] + [
            (f"P{a:02}-P{b:02}", a, b) for a, b in WAVES if b <= end]:
        if lo > hi:
            continue
        group = {t: total(checked[j, t] for j in range(lo, hi + 1)) for t in TASKS}
        group["All"] = total(group.values())
        out[key] = group
    return out


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    parser.add_argument("--end", type=int, default=62)
    args = parser.parse_args()
    data = crosscheck(*(csv_rows(args.record / f"{k}.csv") for k in
                        ("grid", "per-position", "losses")), end=args.end)
    with (args.record / "capacity.json").open(encoding="utf-8") as f:
        require(data == json.load(f), "Aggregate does not reproduce")
    print(json.dumps(data["all"]["All"], sort_keys=True))


if __name__ == "__main__":
    main()
