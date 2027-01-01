"""Score locked answer-free panels on the appropriate physical clock."""

from collections import Counter


def freeze_key(value):
    if isinstance(value, (tuple, list)):
        return tuple(map(freeze_key, value))
    return value


def screen(keys, prompts, votes, arm, common=False):
    if set(keys) != set(prompts) or set(keys) != set(votes):
        raise ValueError("Incomplete lock join")
    if arm not in ("G0", "G1", "G2") or (common and arm == "G2"):
        raise ValueError("Unsupported contrast")
    slots = {r["slot"] for r in keys.values() if arm in r["arms"]}
    if common:
        for control in ("G0", "G1"):
            slots &= {r["slot"] for r in keys.values() if control in r["arms"]}
    counts = Counter()
    by_task = {}
    contexts, positive, sources = set(), set(), set()
    for alias, entry in keys.items():
        if arm not in entry["arms"] or entry["slot"] not in slots:
            continue
        task = prompts[alias]["task"]
        if arm == "G2":
            clip, kind, roles, frames = freeze_key(entry["parent_key"])
            if kind != task or not roles or not frames or not clip:
                raise ValueError("Missing parent support")
            context = clip, task, tuple(sorted(roles)), frames
        else:
            context = entry["evidence_unit"]
            if not context:
                raise ValueError("Unbound control")
        contexts.add(context)
        v = votes[alias]
        if v in {"uncertain", "gap", "inapplicable"}:
            result = v
        elif task == "T1" and v == "localized":
            result = v
        elif task in ("T2", "T3") and v in (
            {"front-left", "front-right", "back-left", "back-right"}
            if task == "T2" else {"forward", "backward", "left", "right"}
        ):
            result = "match" if v == entry["expected_answer"] else "disagree"
        else:
            raise ValueError("Unsupported vote")
        counts[result] += 1
        by_task.setdefault(task, Counter())[result] += 1
        if result in {"match", "localized"}:
            positive.add(context)
            sources.add(entry["slot"])
    return dict(clips=len(slots), cards=counts.total(), outcomes=counts, tasks=by_task,
                contexts=len(contexts), matched_or_localized_contexts=len(positive),
                matched_or_localized_clips=len(sources))
