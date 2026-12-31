"""Three-arm additive generation, teacher reservoir replay and blind-review counts.

The functions use canonical QA dictionaries. Raw and selected rows are private
outputs. The score result contains only aggregate counts and anonymous slots.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import chain
import json
from random import Random

from spatial_pipeline.qa.dataset import validate_record


TASKS = ("T1", "T2", "T3", "T4")
ARMS = ("M0", "M1", "M2")
CONTRASTS = (("M0", "M1"), ("M0", "M2"), ("M1", "M2"))
RATINGS = ("K", "C", "X", "U", "P")
EVAL_FRAMES = (0, 64, 128, 192, 256, 320, 384, 449)
ROLE_COUNT = {"T1": 2, "T2": 3, "T3": 1, "T4": 0}
QUARANTINE_REASONS = (
    "baseline_id_conflict", "baseline_text_conflict",
    "proposal_id_conflict", "proposal_text_conflict", "duplicate", "t4_disallowed",
)


def canonical(rows):
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def key(*parts):
    # Preserve the byte encoding used by course_r12_screen.strkey.
    return sha256(json.dumps(parts).encode()).hexdigest()


def timing(task, frames, targets, video):
    """Mirror r12_screen.timing for the frozen r16 source clock."""
    first, last = frames[0], frames[-1]
    if task in ("T1", "T2"):
        nearest = min(EVAL_FRAMES, key=lambda i: (abs(i - first), i))
        roles = sorted(targets) if task == "T1" else targets
        return abs(first - nearest) <= 7.5, key(video, task, roles, nearest), None
    if task == "T4":
        return True, key(video, task), None
    if task != "T3" or len(targets) != 1 or first % 15 or last % 15 or not 0 < last - first <= 120:
        raise ValueError("Invalid motion window")
    inside = [i for i in EVAL_FRAMES if first <= i <= last]
    if len(inside) >= 2:
        ends = [inside[0], inside[-1]]
    else:
        before = max((i for i in EVAL_FRAMES if i < first), default=None)
        after = min((i for i in EVAL_FRAMES if i > last), default=None)
        ends = [before, after]
    chosen = min(inside, key=lambda i: (abs(2 * i - first - last), i), default=None)
    return len(inside) >= 2, key(video, task, targets, ends), (inside, ends, chosen)


def evidence(row):
    meta = row["metadata"]
    return timing(row["task"], meta["frame_ids"], meta["object_ids"], row["video_path"])


def validate(row):
    validate_record(row)
    task, meta = row["task"], row["metadata"]
    frames, targets = meta["frame_ids"], meta["object_ids"]
    if (
        not isinstance(frames, list) or not frames or
        any(type(i) is not int or not 0 <= i < 450 for i in frames)
        or frames != sorted(set(frames))
        or (task in ("T1", "T2") and len(frames) != 1)
        or not isinstance(targets, list) or len(targets) != ROLE_COUNT[task]
        or any(not isinstance(obj, str) or not obj for obj in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Invalid canonical QA targets or frame sequence")
    # Also reject nonfinite metadata and out-of-protocol windows before sampling.
    evidence(row)
    canonical(row)


def question(row):
    return row["video_path"], row["question"]


def meaning(row):
    ids = row["metadata"]["object_ids"]
    roles = tuple(sorted(ids) if row["task"] == "T1" else ids)
    return row["task"], roles, row["answer"]


def indices(clips):
    """Validate one distinct source per successful slot before merging."""
    slots = [clip["slot"] for clip in clips]
    if (
        any(type(slot) is not int or slot < 1 for slot in slots)
        or slots != sorted(set(slots))
    ):
        raise ValueError("Supply distinct slots in frozen order")
    sources = {}
    baseline = {}
    texts = {}
    for clip in clips:
        slot = clip["slot"]
        rows = list(chain.from_iterable(clip[field] for field in ("baseline", "M1", "M2")))
        videos = {row["video_path"] for row in rows}
        if len(videos) > 1 or videos & sources.keys():
            raise ValueError("One distinct source per slot is required")
        sources.update(dict.fromkeys(videos, slot))
        for row in rows:
            validate(row)
        for row in clip["baseline"]:
            ident, text = row["id"], question(row)
            if ident in baseline or (text in texts and texts[text] != meaning(row)):
                raise ValueError("The unchanged teacher baseline has a QA conflict")
            baseline[ident] = row
            texts[text] = meaning(row)
    return sources, baseline, texts


def merge(clips, baseline, texts):
    # Baseline ownership is global and takes precedence over all proposals, including
    # collisions involving a baseline row in a later registered slot.
    ids, meanings = defaultdict(set), defaultdict(set)
    for clip in clips:
        for row in chain(clip["M1"], clip["M2"]):
            ids[row["id"]].add(canonical(row))
            meanings[question(row)].add(meaning(row))
    raw = {arm: [] for arm in ARMS}
    rejected = {arm: Counter() for arm in ARMS}
    rejected_by_slot = {
        clip["slot"]: {arm: Counter() for arm in ARMS} for clip in clips
    }
    arm_ids = {arm: set(baseline) for arm in ARMS[1:]}
    arm_texts = {arm: set(texts) for arm in ARMS[1:]}
    for clip in clips:
        for arm in ARMS:
            raw[arm].extend(deepcopy(clip["baseline"]))
        for arm in ARMS[1:]:
            for row in clip[arm]:
                word, claim, ident = question(row), meaning(row), row["id"]
                if row["task"] == "T4":
                    reason = "t4_disallowed"
                elif ident in baseline and canonical(row) != canonical(baseline[ident]):
                    reason = "baseline_id_conflict"
                elif word in texts and texts[word] != claim:
                    reason = "baseline_text_conflict"
                elif len(ids[ident]) > 1:
                    reason = "proposal_id_conflict"
                elif len(meanings[word]) > 1:
                    reason = "proposal_text_conflict"
                elif ident in arm_ids[arm] or word in arm_texts[arm]:
                    reason = "duplicate"
                else:
                    raw[arm].append(deepcopy(row))
                    arm_ids[arm].add(ident)
                    arm_texts[arm].add(word)
                    continue
                rejected[arm][reason] += 1
                rejected_by_slot[clip["slot"]][arm][reason] += 1
    original = canonical(raw["M0"])
    for arm in ARMS[1:]:
        retained = [r for r in raw[arm] if r["id"] in baseline]
        if canonical(retained) != original:
            raise RuntimeError("The sampling input lost or modified original rows")
    return raw, rejected, rejected_by_slot


def reservoir(rows, cap):
    """Replay teacher Samples.accept from already constructed canonical records."""
    pools = {task: [] for task in TASKS}
    rng = {task: Random(f"0/{task}") for task in TASKS}
    valid = Counter()
    for row in rows:
        task = row["task"]
        valid[task] += 1
        pool = pools[task]
        if len(pool) < cap:
            pool.append(row)
        elif cap:
            i = rng[task].randrange(valid[task])
            if i < cap:
                pool[i] = row
    return [r for task in TASKS for r in sorted(pools[task], key=lambda x: x["id"])]


def task_flow(arm, raw, selected, baseline, base_selected):
    raw_counts = Counter(r["task"] for r in raw)
    old_counts = Counter(r["task"] for r in selected if r["id"] in baseline)
    added_counts = Counter(r["task"] for r in selected if r["id"] not in baseline)
    raw_added = Counter(r["task"] for r in raw if r["id"] not in baseline)
    selected_ids = {r["id"] for r in selected}
    displaced = Counter(r["task"] for r in base_selected.values() if r["id"] not in selected_ids)
    incoming = Counter(
        r["task"] for r in selected
        if r["id"] in baseline and r["id"] not in base_selected
    )
    return {
        task: {
            "raw": raw_counts[task], "raw_added": raw_added[task],
            "selected": old_counts[task] + added_counts[task],
            "selected_baseline_rows": old_counts[task], "selected_added": added_counts[task],
            "displaced_baseline": displaced[task], "newly_sampled_baseline": incoming[task],
        }
        for task in TASKS
    }


def bundle(clips, cap=2000):
    """Create all three additive streams and one ordered reservoir per arm.

    Each input slot carries its original stream and separately approved proposal
    rows. Conflicting additions are quarantined in both arms. The raw stream
    retains frozen source order with original rows followed by that source's
    admitted additions. Incidental row ordering within an arm remains visible.
    """
    if type(cap) is not int or cap < 0:
        raise ValueError("The task cap must be a nonnegative integer")
    sources, baseline, texts = indices(clips)
    raw, rejected, rejected_by_slot = merge(clips, baseline, texts)
    selected = {arm: reservoir(rows, cap) for arm, rows in raw.items()}
    base_selected = {r["id"]: r for r in selected["M0"]}
    totals = {
        arm: task_flow(arm, raw[arm], selected[arm], baseline, base_selected)
        for arm in ARMS
    }
    slots = {}
    for clip in clips:
        slot = clip["slot"]

        def is_slot(row):
            return sources[row["video_path"]] == slot

        subset = {ident: row for ident, row in base_selected.items() if is_slot(row)}
        slots[str(slot)] = {
            arm: task_flow(
                arm, [r for r in raw[arm] if is_slot(r)],
                [r for r in selected[arm] if is_slot(r)], baseline, subset,
            )
            for arm in ARMS
        }
    flow = {
        "seed": 0,
        "cap_per_task": cap,
        "arms": totals,
        "slots": slots,
        "quarantine": {
            arm: {reason: rejected[arm][reason] for reason in QUARANTINE_REASONS}
            for arm in ARMS
        },
        "quarantine_by_slot": {
            str(slot): {
                arm: {reason: values[arm][reason] for reason in QUARANTINE_REASONS}
                for arm in ARMS
            }
            for slot, values in rejected_by_slot.items()
        },
    }
    checksums = {
        stage: {arm: sha256(canonical(rows)).hexdigest() for arm, rows in streams.items()}
        for stage, streams in (("raw", raw), ("selected", selected))
    }
    return {"raw": raw, "selected": selected, "flow": flow, "checksums": checksums}


def position_index(positions):
    slots = [p["slot"] for p in positions]
    sources = [p["source"] for p in positions if p["source"] is not None]
    if (
        slots != sorted(set(slots))
        or any(type(i) is not int or i < 1 for i in slots)
        or any(type(p["block"]) is not int or p["block"] < 1 for p in positions)
        or any(not isinstance(v, str) or not v for v in sources)
        or len(sources) != len(set(sources))
    ):
        raise ValueError("Malformed registered positions")
    return {p["source"]: p["slot"] for p in positions if p["source"] is not None}


def collect(selected, ratings, known_sources):
    if set(selected) != set(ARMS) or any(r not in RATINGS for r in ratings.values()):
        raise ValueError("Invalid arms or outcome codes")
    seen = {}
    collected = {}
    for arm in ARMS:
        arm_ids = set()
        out = collected[arm] = defaultdict(list)
        for row in selected[arm]:
            validate(row)
            ident, video, task = row["id"], row["video_path"], row["task"]
            fingerprint = canonical(row)
            if video not in known_sources or ident in arm_ids:
                raise ValueError("Duplicate or unregistered selected row")
            if ident in seen and seen[ident] != fingerprint:
                raise ValueError("The same QA ID differs across selected arms")
            seen[ident] = fingerprint
            arm_ids.add(ident)
            timed, unit, motion = evidence(row)
            missing_side = motion is not None and None in motion[1]
            rating = ratings.get(ident, "P")
            if missing_side and rating in ("K", "C"):
                raise ValueError("An accepted motion row requires both endpoint views")
            out[(known_sources[video], task)].append((ident, timed, unit, missing_side, rating))
    if ratings.keys() - seen.keys():
        raise ValueError("A review rating refers to an unselected row")
    return collected


def arm_metrics(rows):
    ratings = Counter(r[-1] for r in rows)
    by_unit = defaultdict(list)
    for r in rows:
        by_unit[r[2]].append(r)
    timed = [r for r in rows if r[1]]
    missing_side = [r for r in rows if r[3]]
    return {
        "rows": len(rows), "ratings": {k: ratings[k] for k in RATINGS},
        "distinct_units": len(by_unit),
        "timing_pass_rows": len(timed), "timing_pass_units": len({r[2] for r in timed}),
        "missing_side_rows": len(missing_side),
        "missing_side_units": len({r[2] for r in missing_side}),
        "K_units": sum(any(r[-1] == "K" for r in group) for group in by_unit.values()),
        "possible_K_units": sum(
            not any(r[-1] == "K" for r in group)
            and any(not r[3] and r[-1] in ("U", "P") for r in group)
            for group in by_unit.values()
        ),
    }


def support(rows):
    certain = any(r[-1] == "K" for r in rows)
    possible = certain or any(not r[3] and r[-1] in ("U", "P") for r in rows)
    return int(certain), int(possible)


def bounds(left, right):
    by_unit = (defaultdict(dict), defaultdict(dict))
    for units, rows in zip(by_unit, (left, right), strict=True):
        for r in rows:
            units[r[2]][r[0]] = r
    a, b = by_unit
    totals = dict.fromkeys((
        "observed_K_delta", "lower", "upper", "confirmed_gains", "confirmed_losses",
        "possible_gains", "possible_losses", "shared_rows", "gained_rows", "lost_rows",
    ), 0)
    for unit in a.keys() | b.keys():
        one, two = a[unit], b[unit]
        shared = one.keys() & two.keys()
        left_only, right_only = one.keys() - shared, two.keys() - shared
        totals["shared_rows"] += len(shared)
        totals["gained_rows"] += len(right_only)
        totals["lost_rows"] += len(left_only)
        totals["observed_K_delta"] += support(two.values())[0] - support(one.values())[0]
        shared_yes, shared_maybe = support([one[r] for r in shared])
        if shared_yes:
            continue
        left_yes, left_maybe = support([one[r] for r in left_only])
        right_yes, right_maybe = support([two[r] for r in right_only])
        lower, upper = right_yes - left_maybe, right_maybe - left_yes
        if shared_maybe:
            # A supported shared row makes this unit contribute zero to both arms.
            lower, upper = min(lower, 0), max(upper, 0)
        totals["lower"] += lower
        totals["upper"] += upper
        totals["confirmed_gains"] += int(lower == 1)
        totals["confirmed_losses"] += int(upper == -1)
        totals["possible_gains"] += int(upper == 1 and lower < 1)
        totals["possible_losses"] += int(lower == -1 and upper > -1)
    return totals


def summary(collected, keys):
    rows = {
        arm: list(chain.from_iterable(collected[arm].get(k, []) for k in keys))
        for arm in ARMS
    }
    return {
        "arms": {arm: arm_metrics(rows[arm]) for arm in ARMS},
        "contrasts": {
            f"{right}-{left}": bounds(rows[left], rows[right])
            for left, right in CONTRASTS
        },
    }


def score(selected, ratings, positions):
    """Aggregate independently reviewed selected rows at the evidence-unit level.

    Missing review defaults to P. Reported bounds concern emitted rows only.
    They do not assign zero potential yield to an unfinished source. Confirmed
    false bindings and device costs require separate receipts.
    """
    known_sources = position_index(positions)
    collected = collect(selected, ratings, known_sources)
    keys = [(p["slot"], task) for p in positions for task in TASKS]
    total = summary(collected, keys)
    slots = {}
    for p in positions:
        slot = p["slot"]
        slots[str(slot)] = {
            "block": p["block"], "source_available": p["source"] is not None,
            **summary(collected, [(slot, t) for t in TASKS]),
            "tasks": {t: summary(collected, [(slot, t)]) for t in TASKS},
        }
    blocks = {}
    for block in sorted({p["block"] for p in positions}):
        members = [p for p in positions if p["block"] == block]
        block_slots = {p["slot"] for p in members}
        blocks[str(block)] = {
            "registered_positions": len(members),
            "positions_without_source": sum(p["source"] is None for p in members),
            **summary(collected, [k for k in keys if k[0] in block_slots]),
        }
    n = len(positions)
    all_sources_available = bool(n and len(known_sources) == n)
    return {
        **total,
        "registered_positions": n,
        "positions_without_source": n - len(known_sources),
        "all_sources_available": all_sources_available,
        "tasks": {task: summary(collected, [k for k in keys if k[1] == task]) for task in TASKS},
        "positions": slots,
        "blocks": blocks,
        "contrasts": {
            name: {
                **result,
                "lower_per_registered_position": result["lower"] / n if all_sources_available else None,
                "upper_per_registered_position": result["upper"] / n if all_sources_available else None,
                "positive_lower_bound_blocks": sum(b["contrasts"][name]["lower"] > 0 for b in blocks.values()),
            }
            for name, result in total["contrasts"].items()
        },
        "bound_scope": "selected_rows_only",
    }
