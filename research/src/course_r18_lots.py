"""Keep strict annotations, mechanical eligibility and weak lot decisions separate."""

from collections import Counter
from hashlib import sha256
from random import Random


TASKS = ("T1", "T2", "T3", "T4")
TIERS = ("Gold", "Silver", "Pending", "Rejected")
RATINGS = {"K", "C", "X", "U", "P"}


def _by_id(rows):
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows) or any(not isinstance(k, str) or not k for k in index):
        raise ValueError("Duplicate or invalid QA key")
    for r in rows:
        if r["task"] not in TASKS or not r["unit"] or not r["group"]:
            raise ValueError("Invalid evidence key")
    return index


def _tie(row):
    return sha256(("r18-lot-v1|" + row["id"]).encode()).hexdigest()


def _risk(row):
    return (-int("edge" in row["risk"]), {"T1": 0, "T3": 1, "T2": 2, "T4": 3}[row["task"]], _tie(row))


def lot_draw(rows):
    """The caller must supply only unreviewed and unheld survivors."""
    _by_id(rows)
    if any(r["held"] or r["prior"] != "P" for r in rows):
        raise ValueError("Known disposition in fresh draw")
    ranked = sorted(rows, key=_tie)
    return {"general": [r["id"] for r in ranked[:4]],
            "targeted": [r["id"] for r in sorted(ranked[4:], key=_risk)[:2]]}


def final_draw(rows):
    """Sample a frozen membership only. This never authorizes training."""
    index = _by_id(rows)
    if len(index) != 1000 or any(
        r["held"] or r["tier"] not in ("Gold", "Silver")
        or r["decision"] not in ("K", "P")
        or (r["decision"] == "K") != (r["tier"] == "Gold")
        or not r["automatic"] or not r["lot_accepted"] for r in rows
    ):
        raise ValueError("A frozen set needs 1,000 independently eligible records")
    if len({(r["source"], r["task"], r["unit"]) for r in rows}) != 1000:
        raise ValueError("Repeated evidence under the one-per-unit policy")
    general = Random(18001).sample(sorted(index), 60)
    unused = [index[i] for i in set(index) - set(general)]
    return {"random": general, "risk": [r["id"] for r in sorted(unused, key=_risk)[:20]]}


def group(row):
    return row["source"], row["task"], row["group"]


def assign(rows, states, completed, *, quarantine=(), passed_lots=()):
    """Reconcile per-question decisions. Only externally authenticated lot receipts count."""
    index = _by_id(rows)
    if set(states) != set(index) or not set(completed) <= set(index):
        raise ValueError("Inconsistent mechanical and rating inventories")
    if not set(completed.values()) <= RATINGS:
        raise ValueError("Invalid decision")
    blocked = set(quarantine)
    ratings = {}
    for k, r in index.items():
        old = r["prior"]
        if old not in RATINGS or (old != "P" and completed.get(k, old) != old):
            raise ValueError("A historical judgment cannot change")
        decision = completed.get(k, old)
        ratings[k] = decision
        if decision in ("C", "X") or r["held"]:
            blocked.add(group(r))
    tiers = {}
    for key, row in index.items():
        held = group(row) in blocked
        decision = ratings[key]
        automatic = states[key] == "pending_audit"
        lot = row["lot"] in passed_lots
        if held:
            tier = "Rejected"
        elif decision == "K":
            tier = "Gold"
        elif decision == "P" and key not in completed and automatic and lot:
            tier = "Silver"
        else:
            tier = "Pending"
        tiers[key] = dict(tier=tier, decision=decision, held=held, automatic=automatic,
                          lot_accepted=lot, release_candidate=automatic and lot and tier in {"Gold", "Silver"})
    return tiers


def counts(tiers):
    result = Counter(v["tier"] for v in tiers.values())
    if result.keys() - set(TIERS):
        raise ValueError("Unknown tier")
    return {t: result[t] for t in TIERS}
