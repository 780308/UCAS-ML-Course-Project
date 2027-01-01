"""A distinct teacher-label baseline and an independent path lot decision.

Inputs must already be authenticated against the production ledger. No review
verdict, generated label or historical lot is changed by this module.
"""

from collections import Counter, defaultdict
from hashlib import sha256
from random import Random


def tie(key):
    return sha256(("1901|" + key).encode()).digest()


def unit(fact):
    return fact["source"], fact["task"], fact["unit"]


def connected(fact):
    return fact["source"], fact["task"], fact["group"]


def meaning(fact):
    roles = fact["roles"]
    if fact["task"] == "T1":
        roles = sorted(roles)
    return fact["source"], fact["task"], tuple(roles), tuple(fact["interval"])


def support_penalty(f):
    risks = set(f["risk"])
    return (int(not f["timed"]) * 2 + len(risks) + int("depth_tail" in risks)
            + 2 * int(f["task"] == "T1" and not f["distance"].get("stable", False))
            + 3 * int(f["task"] == "T3" and f["pair"] != "continuous"))


def eligible(f, status):
    if f["held"] or status["held"] or status["decision"] not in ("K", "P") or f["unknown"]:
        return False
    if set(f["risk"]) & {"nonpositive", "tracking_gap", "lost_margin", "mask_overlap", "small_mask"}:
        return False
    return f["task"] != "T3" or f["pair"] == "continuous"


def diversity(a, b):
    """Intersection over union in time, with identical point queries kept together."""
    common = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    spread = max(a[1], b[1]) - min(a[0], b[0])
    return common / spread if spread else 1.0


def select(facts, levels, questions, blocked_units, blocked_groups, supported, n=1000):
    if set(facts) != set(levels) or set(questions) != set(facts):
        raise ValueError("Inventory mismatch")
    buckets = defaultdict(list)
    for k, f in facts.items():
        if f["id"] != k or questions[k]["task"] != f["task"] or questions[k]["id"] != k:
            raise ValueError("Invalid join")
        if (eligible(f, levels[k]) and unit(f) not in blocked_units
                and connected(f) not in blocked_groups):
            buckets[unit(f)].append(k)
    # Keep different source units first. Every subsequent pass takes at most
    # one new role/time query per unit, with prior query times already fixed.
    picked, texts, semantics = [], set(), set()
    use = Counter()
    history = defaultdict(list)

    def rank(k):
        f = facts[k]
        *roles, window = meaning(f)
        old = history[tuple(roles)]
        iou = max((diversity(window, x) for x in old), default=0)
        distance = min((abs(x[0]-window[0]) + abs(x[1]-window[1]) for x in old), default=900)
        return (k not in supported, iou >= 0.8, support_penalty(f),
                not f["timed"], iou, -distance, use[f["source"]], tie(k))

    while len(picked) < n:
        candidates = [min(v, key=rank) for v in buckets.values() if v]
        if not candidates:
            raise ValueError("Cannot fill the budget without a duplicate or a blocked row")
        for k in sorted(candidates, key=rank):
            f, q = facts[k], questions[k]
            buckets[unit(f)].remove(k)
            text = (q["video_path"], " ".join(q["question"].casefold().split()))
            key = meaning(f)
            if f["task"] == "T3" and any(
                diversity(key[-1], window) >= 0.8 for window in history[key[:-1]]
            ):
                continue
            if key in semantics or text in texts:
                continue
            semantics.add(key)
            texts.add(text)
            use[f["source"]] += 1
            history[key[:-1]].append(key[-1])
            picked.append(k)
            if len(picked) == n:
                break
    return sorted(picked, key=lambda k: tie("order|" + k))


def draw(keys, facts):
    if len(keys) != len(set(keys)) or len(keys) != 1000:
        raise ValueError("A complete distinct freeze is required")
    random = Random(19001).sample(sorted(keys), 60)
    risk = sorted(set(keys) - set(random),
                  key=lambda k: (-support_penalty(facts[k]), tie(k)))[:20]
    return {"random": random, "risk": risk}


def silver_path(f, status, seen, technical, locks, answer):
    """One source-path lot. A clear vote in just one stage never suffices."""
    return (f["task"] == "T4" and not seen and eligible(f, status)
            and status["decision"] == "P" and status["automatic"]
            and not f["risk"] and f["timed"] and technical
            and answer in {"straight", "right turn", "left turn", "u-turn"}
            and set(locks) == {"eight1", "eight2", "film1", "film2"}
            and all(value == answer for value in locks.values()))


def verify_rows(originals, rows, manifest):
    """Fail closed on any change to content, order or media mapping."""
    if len(rows) != 1000 or len(originals) != 1000 or manifest["samples"] != 1000:
        raise ValueError("Incorrect training budget")
    ids = [q["id"] for q in originals]
    if len(set(ids)) != 1000 or ids != manifest["selected_qa_ids"]:
        raise ValueError("Wrong ID mapping")
    if len({(q["video_path"], " ".join(q["question"].casefold().split()))
            for q in originals}) != 1000:
        raise ValueError("Duplicate training prompt")
    for q, row in zip(originals, rows, strict=True):
        v = q["video_path"]
        sha = manifest["video_sha256"][v]
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha) or v != f"videos/{sha}.mp4":
            raise ValueError("Unsafe media identity")
        expected = [{"role": "user", "content": "<video>" + q["question"]},
                    {"role": "assistant", "content": q["answer"]}]
        if row != {"messages": expected, "videos": [v]} or "<video>" in q["question"] + q["answer"]:
            raise ValueError("Noncanonical ShareGPT record")
    if ({q["video_path"] for q in originals} != set(manifest["video_sha256"])
            or len(manifest["video_sha256"]) != manifest["unique_videos"]
            or Counter(q["task"] for q in originals) != manifest["task_distribution"]):
        raise ValueError("Inconsistent manifest")


def census_blockers(facts, levels, questions, previous, census, paths):
    """Account for every unheld survivor without rewriting any historical decision."""
    expected = {k for k, s in levels.items()
                if s["automatic"] and not s["held"] and s["decision"] in {"K", "P"}}
    if set(census) & set(paths) or set(census) | set(paths) != expected:
        raise ValueError("Census incomplete")
    blocked = {unit(facts[k]) for k, mark in previous.items() if mark != "possible"}
    supported = {k for k, s in levels.items() if s["decision"] == "K"}
    for k, verdict in census.items():
        f = facts[k]
        if f["task"] == "T4":
            raise ValueError("Camera paths require two readers")
        target = "localized" if f["task"] == "T1" else questions[k]["answer"]
        if verdict != target:
            blocked.add(unit(f))
    for k, result in paths.items():
        f = facts[k]
        if f["task"] != "T4" or set(result["votes"]) not in (
                {"eight1", "eight2"}, {"eight1", "eight2", "film1", "film2"}):
            raise ValueError("Missing path review")
        if (not result["stable"] or not all(v == questions[k]["answer"]
                                            for v in result["votes"].values())):
            blocked.add(unit(f))
        elif result["eligible"]:
            supported.add(k)
    return blocked, supported
