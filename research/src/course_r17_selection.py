"""Prospective review order, matched selection and authenticated production batches.

The operator commits each digest in an external ledger before issuing any view.
All item-level return values belong to the private training-side experiment.
"""

from collections import Counter
from hashlib import sha256
import hmac
import re

from course_r17_capacity import STAGES, STRATEGIES, TASKS, compare
from course_r16_blind import review_order
from course_r16_controls import registration_pin
from course_r16_counts import (
    ARMS,
    RATINGS,
    arm_metrics,
    bounds,
    canonical,
    evidence,
    validate,
)
from course_r17_production import checked_batch

HEX = re.compile(r"[a-f0-9]{64}")


def require(flag, message):
    if not flag:
        raise ValueError(message)


def selection_digest(batch):
    """Hash ordered rows, all decisions, the crosswalk and upstream receipts."""
    return sha256(canonical(["r17-frozen-review-v1", batch])).hexdigest()


def review_production(registry, inputs, replay, screening):
    """Use only with replay and screening created in the authenticated process."""
    require(set(inputs) == {"schedule", "batch", "code", "sources"}, "Upstream fields")
    require(
        all(
            isinstance(inputs[k], str) and HEX.fullmatch(inputs[k])
            for k in ("schedule", "batch", "code")
        ),
        "Upstream digest",
    )
    by_slot = {item["slot"]: item for item in inputs["sources"]}
    require(
        list(by_slot) == [slot["slot"] for slot in replay["slots"]]
        and len(by_slot) == len(inputs["sources"]),
        "Incomplete position registration",
    )
    for record in replay["slots"]:
        bound = by_slot[record["slot"]]
        if record["status"] in ("completed", "zero"):
            require(
                set(bound)
                == {
                    "slot",
                    "outer",
                    "tree",
                    "manifest",
                    "selected",
                    "stock_selected_sha256",
                },
                "Incomplete worker receipt",
            )
            require(
                all(
                    isinstance(v, str) and HEX.fullmatch(v)
                    for k, v in bound.items()
                    if k != "slot"
                ),
                "Malformed worker receipt",
            )
            require(
                record["stock"].get("selected_sha256")
                == bound["stock_selected_sha256"],
                "Changed worker samples",
            )
        else:
            require(
                record["status"] == "excluded"
                and bound == {"slot": record["slot"], "excluded": True},
                "Do not issue a partial batch",
            )
    plan = checked_batch(registry, replay, screening["rows"])
    result = dict(
        registry=registry,
        inputs=inputs,
        production=replay,
        screening=screening,
        plan=plan,
    )
    return result, selection_digest(result)


def reopen_production(batch, expected, inputs):
    """Reject same-count substitutions or drift from externally verified bytes."""
    require(selection_digest(batch) == expected, "Production data changed")
    require(canonical(inputs) == canonical(batch["inputs"]), "Upstream receipt changed")
    original, pin = review_production(
        batch["registry"], inputs, batch["production"], batch["screening"]
    )
    require(
        pin == expected and canonical(original) == canonical(batch),
        "Audit draw changed",
    )
    return original


def strategies(registry, registry_digest, completed, selected, structural, *, raw):
    """Keep the complete six-by-four grid, differentiating failures from empty output."""
    require(registration_pin(registry) == registry_digest, "Registration changed")
    position = {p["slot"]: p["source"] for p in registry}
    require(
        all(
            type(k) is int and k in position and position[k] == v
            for k, v in completed.items()
        ),
        "Unknown or substituted source",
    )
    rows = {r["id"]: r for r in selected}
    require(len(rows) == len(selected) == len(structural), "M0 row count")
    pre = {r["id"]: r for r in raw}
    require(
        len(pre) == len(raw)
        and set(rows) <= set(pre)
        and all(r["video_path"] in completed.values() for r in raw)
        and all(canonical(r) == canonical(pre[k]) for k, r in rows.items()),
        "Raw and sampled M0 differ",
    )
    valid = Counter((r["video_path"], r["task"]) for r in raw)
    summary, members = compare(structural)
    require(set(members["raw"]["S0"]) == set(rows), "M0 membership")
    for s in structural:
        r = rows[s["id"]]
        validate(r)
        timed, unit, _ = evidence(r)
        require(
            s["clip"] == r["video_path"]
            and s["clip"] in completed.values()
            and s["task"] == r["task"]
            and timed == s["timed"]
            and unit == s["unit"],
            "Mismatched structural evidence",
        )
    grid = []
    for p in registry:
        available = p["slot"] in completed
        for task in TASKS:
            ids = {
                s["id"]
                for s in structural
                if s["clip"] == p["source"] and s["task"] == task
            }
            cells = {
                step: {k: [x for x in members[step][k] if x in ids] for k in STRATEGIES}
                for step in STAGES
            }
            size = min(2, *(len(v) for v in cells["capped"].values()))
            require(
                all(len(v) == size for v in cells["matched"].values()),
                "Unbalanced match",
            )
            total = valid[p["source"], task]
            grid.append(
                dict(
                    slot=p["slot"],
                    block=p["block"],
                    status=(
                        "unavailable"
                        if not available
                        else "observed"
                        if ids
                        else "sampled_out"
                        if total
                        else "true_zero"
                    ),
                    task=task,
                    valid=total if available else None,
                    selected=len(ids) if available else None,
                    matched_quota=size,
                    **cells,
                )
            )
    require(len(grid) == 24, "Short grid")
    for task, item in summary["by_task"].items():
        subset = [cell for cell in grid if task in ("all", cell["task"])]
        item["registered_strata"] = {
            "total": len(subset),
            "unavailable": sum(r["status"] == "unavailable" for r in subset),
            "true_zero": sum(r["status"] == "true_zero" for r in subset),
            "sampled_out": sum(r["status"] == "sampled_out" for r in subset),
            "observed_no_match": sum(
                r["status"] == "observed" and not r["matched_quota"] for r in subset
            ),
            "matched": sum(r["matched_quota"] > 0 for r in subset),
        }
    return dict(
        summary=summary,
        members=members,
        grid=grid,
        selected_sha256=sha256(canonical(selected)).hexdigest(),
    )


def method_queue(selected, sources, secret, matched):
    """Apply the four priority levels before the first answer-free packet is issued."""
    study = review_order(selected, sources, secret)
    count = Counter(r["id"] for k in ARMS for r in selected[k])
    common = {ident for ident, n in count.items() if n == len(ARMS)}

    def rank(ident):
        return hmac.new(secret, ident.encode(), sha256).hexdigest()

    controls = set()
    for source in sources:
        options = [
            r["id"]
            for r in study.values()
            if r["video_path"] == source and r["id"] in common
        ]
        if options:
            controls.add(min(options, key=rank))
    shared = set().union(*(matched[k] for k in STRATEGIES))
    require(shared <= {r["id"] for r in selected["M0"]}, "Stray match")

    def priority(ident):
        if ident not in common:
            return 0
        if ident in controls:
            return 1
        return 2 if ident in shared else 3

    result = sorted(
        study.items(), key=lambda p: (priority(p[1]["id"]), rank(p[1]["id"]))
    )
    return [dict(alias=a, id=r["id"], priority=priority(r["id"])) for a, r in result]


def paired_selection(plan, selected, strict):
    """Project one validated strict union onto the matched r17 draws."""
    rows = {r["id"]: r for r in selected}
    require(
        set(rows) <= set(strict) and all(v in RATINGS for v in strict.values()),
        "Strict codes",
    )
    require(
        len(rows) == len(selected)
        and set(rows) == set(plan["members"]["raw"]["S0"])
        and sha256(canonical(selected)).hexdigest() == plan["selected_sha256"],
        "Different comparison population",
    )

    def compact(ident):
        r = rows[ident]
        timed, unit, motion = evidence(r)
        missing = motion is not None and None in motion[1]
        require(not (missing and strict[ident] in ("K", "C")), "Unsupported endpoint")
        return (ident, timed, unit, missing, strict[ident])

    def summary(cells):
        members = {
            k: [compact(i) for c in cells for i in c["matched"][k]] for k in STRATEGIES
        }
        return dict(
            strategies={k: arm_metrics(d) for k, d in members.items()},
            bounds={
                b + "-" + a: bounds(members[a], members[b])
                for a, b in zip(STRATEGIES, STRATEGIES[1:])
            },
        )

    grid = plan["grid"]
    blocks = sorted({c["block"] for c in grid})
    outcome = summary(grid)
    by_block = {str(i): summary([c for c in grid if c["block"] == i]) for i in blocks}
    by_task = {t: summary([c for c in grid if c["task"] == t]) for t in TASKS}
    decisions = {}
    for a, b in zip(STRATEGIES, STRATEGIES[1:]):
        k = b + "-" + a
        s0, s1 = (outcome["strategies"][s]["ratings"] for s in (a, b))
        real_difference = outcome["bounds"][k]["gained_rows"] > 0
        complete = not any(c["status"] == "unavailable" for c in grid) and all(
            v["P"] == 0 and v["U"] == 0 for v in (s0, s1)
        )
        positive = sum(v["bounds"][k]["lower"] > 0 for v in by_block.values())
        status = (
            "capacity_only"
            if not real_difference
            else "incomplete"
            if not complete
            else "signal"
            if outcome["bounds"][k]["lower"] > 0
            and positive >= 2
            and s1["X"] <= s0["X"]
            else "no_signal"
        )
        decisions[k] = dict(
            different=real_difference,
            determinate=complete,
            positive_blocks=positive,
            status=status,
        )
    return dict(
        overall=outcome, by_block=by_block, by_task=by_task, decisions=decisions
    )
