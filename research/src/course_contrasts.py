"""Timing and within-group contrasts on the validated 30 s course grid.

All selectors are answer-independent. Callers provide only source, track,
question-time and ID fields. Optional support flags are applied after selection.
"""

from collections import Counter
from itertools import combinations

from course_evidence import INDICES, TIMES, TOL, in_window, review_plan


TASKS = ("T1", "T2", "T3", "T4")


def timing_pass(task, member):
    if task in ("T1", "T2"):
        return member["gap"] <= 0.5 + TOL
    if task == "T3":
        return len(member["samples"]) >= 2
    if task == "T4":
        return True
    raise ValueError("Unknown task")


def evidence_frames(task, member):
    if task in ("T1", "T2"):
        index = min(range(len(TIMES)), key=lambda i: abs(TIMES[i] - member["start"]))
        return (INDICES[index],)
    if task == "T3":
        return tuple(member["samples"])
    if task == "T4":
        return INDICES
    raise ValueError("Unknown task")


def variants(rows):
    """Within each passing group compare cap two with two diversity rules."""
    rows = list(rows)
    plan = review_plan(rows)
    by_id = {r["id"]: r for r in rows}
    groups = []
    for g in plan:
        task = g["task"]
        passed = [x for x in g["members"] if timing_pass(task, x)]
        if not passed:
            continue
        first = passed[0]
        if first["id"] != g["representative"] or not g["time_pass"]:
            raise ValueError("The passing group has an ineligible representative")
        roles = by_id[first["id"]]["metadata"]["object_ids"]
        changed = []
        for other in passed[1:]:
            roles_changed = (task == "T2" and
                             by_id[other["id"]]["metadata"]["object_ids"] != roles)
            frames_changed = evidence_frames(task, other) != evidence_frames(task, first)
            changed.append(dict(item=other["id"], frames=frames_changed, roles=roles_changed,
                                time=other["start"] != first["start"] or other["end"] != first["end"]))
        groups.append(dict(task=task, representative=first["id"], extra=changed))
    return groups


def contrast_counts(rows, support=None):
    """Return structural opportunities and optional paired RGB-only outcomes."""
    comparisons = variants(rows)
    if support is not None:
        needed = {g["representative"] for g in comparisons}
        needed.update(x["item"] for g in comparisons for x in g["extra"])
        if set(support) != needed or any(type(b) is not bool for b in support.values()):
            raise ValueError("Expected one Boolean flag per time-passing ID")
    output = []
    for task in TASKS:
        groups = [g for g in comparisons if g["task"] == task]
        extra = [x for g in groups for x in g["extra"]]
        row = dict(task=task, passing_groups=len(groups), variants=len(extra),
                   groups_with_variants=sum(bool(g["extra"]) for g in groups),
                   changed_frames=sum(x["frames"] for x in extra),
                   changed_roles=sum(x["roles"] for x in extra),
                   changed_times=sum(x["time"] for x in extra),
                   same_frames_and_roles=sum(not (x["frames"] or x["roles"]) for x in extra))
        if support is not None:
            outcomes = Counter()
            for g in groups:
                rep = support[g["representative"]]
                any_extra = any(support[x["item"]] for x in g["extra"])
                outcomes["rep"] += rep
                outcomes["rescued"] += not rep and any_extra
                outcomes["second"] += rep and any_extra
                for x in g["extra"]:
                    outcomes[rep, support[x["item"]]] += 1
            row.update(rep_supported=outcomes["rep"], additional_supported=outcomes[False, True] + outcomes[True, True],
                       both=outcomes[True, True], neither=outcomes[False, False],
                       extra_only=outcomes[False, True], rep_only=outcomes[True, False],
                       recoverable_groups=outcomes["rescued"], both_supported_groups=outcomes["second"])
        for rule in ("priority", "frame", "frame_or_role"):
            picks = []
            for group in groups:
                for x in group["extra"]:
                    if rule == "priority" or x["frames"] or (rule == "frame_or_role" and x["roles"]):
                        picks.append(x["item"])
                        break
            row[rule + "_extras"] = len(picks)
            if support is not None:
                row[rule + "_supported_extras"] = sum(support[k] for k in picks)
        output.append(row)
    return output


def grid_counts(duration):
    """Discrete hypothetical windows, uniform start over 0..29-duration."""
    if type(duration) is not int or not 3 <= duration <= 8:
        raise ValueError("Expected a duration on the course geometry grid")
    return Counter(len(in_window(i, i + duration)) for i in range(30 - duration))


def motion_summary(rows):
    """Use selected rows before grouping. Overlap is closed and same-track only."""
    windows = []
    for row in rows:
        if row["task"] != "T3":
            continue
        meta = row["metadata"]
        times = meta["timestamps_s"]
        if len(times) < 4 or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("Expected at least four increasing motion timestamps")
        a, b = times[0], times[-1]
        if any(abs(t - round(t)) > TOL or not 0 <= t <= 29 for t in times):
            raise ValueError("Expected seconds on the verified 1 Hz grid")
        d = round(b) - round(a)
        count = grid_counts(d)
        if len(meta["object_ids"]) != 1:
            raise ValueError("Expected one motion track")
        key = (row["video_path"], meta["object_ids"][0])
        windows.append((key, a, b, len(in_window(a, b)), (count[0] + count[1]) / (30 - d)))
    histogram = Counter(w[3] for w in windows)
    if set(histogram) - {0, 1, 2}:
        raise ValueError("Unexpected sampling count")
    misses = histogram[0] + histogram[1]
    n = len(windows)
    overlaps = sum(x[0] == y[0] and max(x[1], y[1]) <= min(x[2], y[2]) + TOL
                   for x, y in combinations(windows, 2))
    return dict(selected=n, zero=histogram[0], one=histogram[1], two_or_more=histogram[2],
                misses=misses, miss_rate=misses / n if n else None,
                at_least_half=(2 * misses >= n) if n else None,
                matched_grid_rate=sum(w[4] for w in windows) / n if n else None,
                tracks=len({w[0] for w in windows}), overlapping_pairs=overlaps)
