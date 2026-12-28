"""Answer-independent grouping for the course pilot, after media verification.

Input rows follow the canonical schema. Video paths must already be unique
per media digest. The course time grid here is for verified 450-frame clips
at 15 fps. This module never runs inference or reads the answer field.
"""

from collections import Counter, defaultdict
from math import isfinite


INDICES = tuple(i * 449 // 7 for i in range(8))
TIMES = tuple(i / 15 for i in INDICES)
TOL = 1e-6


def in_window(start, end):
    return [i for i, time in zip(INDICES, TIMES) if start - TOL <= time <= end + TOL]


def group_rows(rows):
    """Return the grouping key and members for each connected component."""
    buckets = defaultdict(list)
    seen = set()
    for row in rows:
        task = row["task"]
        meta = row["metadata"]
        objects = tuple(sorted(meta["object_ids"]))
        times = meta["timestamps_s"]
        if row["id"] in seen:
            raise ValueError("Duplicate QA ID")
        seen.add(row["id"])
        expected = {"T1": 2, "T2": 3, "T3": 1, "T4": 0}[task]
        if len(set(objects)) != expected or len(objects) != expected:
            raise ValueError("Unexpected object tuple")
        if (not times or not all(isfinite(t) and 0 <= t < 30 for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError("Invalid timestamps")
        if task in ("T1", "T2") and len(times) != 1:
            raise ValueError("Expected one query time")
        if task == "T3" and (len(times) < 4 or times[-1] - times[0] > 8 + TOL):
            raise ValueError("Invalid motion interval")
        samples = in_window(times[0], times[-1])
        gap = min(abs(t - times[0]) for t in TIMES)
        buckets[row["video_path"], task, objects].append({
            "id": row["id"], "start": times[0], "end": times[-1],
            "samples": samples, "gap": gap,
        })

    for key, items in sorted(buckets.items()):
        task = key[1]
        if task == "T4" and len(items) != 1:
            raise ValueError("More than one camera question per video")
        if task != "T3":
            yield key, sorted(items, key=lambda x: (x["gap"], x["id"]))
            continue
        # Intervals touching at their endpoints also share evidence.
        component = []
        right = -1
        for item in sorted(items, key=lambda x: (x["start"], x["id"])):
            if component and item["start"] > right + TOL:
                yield key, sorted(component, key=motion_priority)
                component = []
            right = max(right, item["end"])
            component.append(item)
        yield key, sorted(component, key=motion_priority)


def motion_priority(item):
    return -len(item["samples"]), item["start"] - item["end"], item["id"]


def review_plan(rows):
    """Freeze one representative per group and a bounded visual audit."""
    groups = []
    for (video, task, objects), members in group_rows(rows):
        rep = members[0]
        if task in ("T1", "T2"):
            passes = rep["gap"] <= 0.5 + TOL
        elif task == "T3":
            passes = len(rep["samples"]) >= 2
        else:
            passes = True
        groups.append(dict(video=video, task=task, objects=objects, members=members,
                           representative=rep["id"], time_pass=passes))
    counts = Counter()
    for group in sorted(groups, key=lambda g: g["representative"]):
        key = group["video"], group["task"]
        limited = group["task"] in ("T1", "T2")
        group["inspect"] = group["time_pass"] and (not limited or counts[key] < 3)
        counts[key] += group["inspect"]
    return groups
