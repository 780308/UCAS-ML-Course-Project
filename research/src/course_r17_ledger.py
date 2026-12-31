"""Cumulative production books for authenticated, consecutively sealed batches.

Public callers must keep item-level data, labels, identities, masks, references
and decision receipts private. Only the separately projected totals are public.
"""

from collections import Counter
from dataclasses import dataclass
from course_evidence import group_rows
from course_r16_counts import canonical, TASKS, RATINGS
from course_r17_production import _review_rows, _registration, clean_m0, checked_batch
from course_r17_export import Inventory, build_inventory, select_pilot
from course_r17_release import require, group_holds
from course_r17_confirmation import checked_clearances, confirmed_ratings


def _component(record):
    return record["slot"], record["task"], record["group"]


def _membership(rows, facts):
    """Require a bijection between registered groups and connected components."""
    book = {r["id"]: _component(r) for r in facts}
    used = set()
    for _, part in group_rows(rows):
        refs = {book[r["id"]] for r in part}
        require(len(refs) == 1 and used.isdisjoint(refs), "Changed evidence components")
        used.update(refs)
    require(used == set(book.values()), "Missing group")


def quarantine_neighbours(production, facts):
    """Find components linked to conflicts, even through removed motion windows."""
    flagged = {q["ordinal"] for q in production["quarantine"]}
    if not flagged:
        return set()
    groups = {r["id"]: _component(r) for r in facts}
    raw = {i: r for i, r in enumerate(production["raw"], 1)}
    survivors = {
        r["id"]: i for i, r in reversed(list(raw.items())) if r["id"] in groups
    }
    reverse = {i: key for key, i in survivors.items()}
    affected = set()
    camera = {raw[i]["video_path"] for i in flagged if raw[i]["task"] == "T4"}
    affected.update(
        groups[k]
        for k, i in survivors.items()
        if raw[i]["task"] == "T4" and raw[i]["video_path"] in camera
    )
    rows = [v | {"id": str(i)} for i, v in raw.items() if v["task"] != "T4"]
    for _, part in group_rows(rows):
        ids = {int(r["id"]) for r in part}
        if ids & flagged:
            affected.update(groups[reverse[i]] for i in ids & reverse.keys())
    return affected


def audit_map(plan):
    audit = plan["audit"]
    require(len(audit["rounds"]) == 2, "Two audit rounds required")
    used, lookup = set(), {}
    for name, sequence in zip(
        ("round_1", "round_2", "risk"), [*audit["rounds"], audit["risk"]], strict=True
    ):
        require(
            len({r["task"] for r in sequence}) == len(sequence),
            "Repeated task in a draw",
        )
        for record in sequence:
            require(
                record["id"] not in lookup
                and record["unit"] not in used
                and (name != "risk" or record["grade"] in ("B", "C")),
                "Invalid or reused audit unit",
            )
            used.add(record["unit"])
            lookup[record["id"]] = name
    return lookup


def concatenate(tables):
    """Validate source order and raw-to-clean flow without using assigned scores."""
    require(
        1 <= len(tables) <= 13,
        "Expected a nonempty prefix of the production allocation",
    )
    registry = tables[0]["registry"]
    ordered = []
    facts = []
    audit = {}
    slots = []
    index = {}
    ids = []
    all_rows = []
    total_dup = total_held = 0
    for n, table in enumerate(tables):
        require(registry == table["registry"], "Registry drift")
        prod, screen = table["production"], table["screening"]["rows"]
        positions = [s["slot"] for s in prod["slots"]]
        by_slot, receipt = _registration(registry, positions)
        require(
            positions[0] == 5 * n + 1 and prod["registry_sha256"] == receipt,
            "Batch order or pin",
        )
        require(
            canonical(checked_batch(registry, prod, screen))
            == canonical(table["plan"]),
            "Changed audit inputs",
        )
        reviewed = _review_rows(prod, screen)
        _membership(prod["candidates"], reviewed)
        current = audit_map(table["plan"])
        require(set(current).isdisjoint(audit), "Invalid repeated membership")
        audit.update(current)
        for slot in prod["slots"]:
            source = "videos/" + by_slot[slot["slot"]] + ".mp4"
            status = slot["status"]
            valid = slot.get("native_valid_total")
            count = sum(slot["tasks"][t]["raw"] for t in TASKS)
            if status in ("completed", "zero"):
                require(
                    slot["video"] == source
                    and count == valid
                    and (status == "zero") == (count == 0),
                    "Worker length or status mismatch",
                )
                index[source] = slot["slot"]
            else:
                require(
                    status in ("failed", "excluded")
                    and count == 0
                    and valid is None
                    and slot["native"] is None,
                    "Do not assign a zero yield to a failed slot",
                )
            slots.append(slot)
        for row in prod["raw"]:
            k = index[row["video_path"]]
            require(k in positions, "Mixed batch sources")
            ordered.append((k, row))
        require(
            Counter(k for k, _ in ordered if k in positions)
            == Counter(
                {
                    r["slot"]: sum(x["raw"] for x in r["tasks"].values())
                    for r in prod["slots"]
                }
            ),
            "Per-source flow mismatch",
        )
        facts.extend(screen)
        all_rows.extend(prod["candidates"])
        ids.extend(r["id"] for r in prod["candidates"])
        total_dup += len(prod["duplicates"])
        total_held += len(prod["quarantine"])
    require(len(set(ids)) == len(ids), "Cross-batch ID collision")
    combined = clean_m0(ordered)
    require(
        canonical(combined["candidates"]) == canonical(all_rows)
        and len(combined["duplicates"]) == total_dup
        and len(combined["quarantine"]) == total_held,
        "New conflict or candidate change across batches",
    )
    combined.update(raw=[r for _, r in ordered], slots=slots)
    return combined, facts, audit


def distribution(facts, grades, audited, strict):
    """Create additive counts, including outcomes for every uninspected parent."""
    ids = [r["id"] for r in facts]
    observations = Counter(grades[k] for k in ids)
    require(
        set(observations) <= set(RATINGS) and len(ids) == len(set(ids)),
        "Outcomes must partition parents",
    )
    return dict(
        rows=len(ids),
        units=len({r["unit"] for r in facts}),
        groups=len({_component(r) for r in facts}),
        timed=sum(r["timed"] for r in facts),
        A=sum(r["grade"] == "A" for r in facts),
        B=sum(r["grade"] == "B" for r in facts),
        C_grade=sum(r["grade"] == "C" for r in facts),
        covered=sum(i in audited for i in ids),
        strict=sum(i in strict for i in ids),
        **{code: observations[code] for code in RATINGS},
    )


@dataclass(frozen=True)
class Ledger:
    production: dict
    structural: list
    audit: dict
    primitive: dict
    ratings: dict
    motion: dict
    held: set
    inventory: object
    pilot: list
    summary: dict


def produce(
    tables,
    packs,
    *,
    regions=None,
    mask_at=None,
    repairs=(),
    approvals=(),
    clearances=(),
):
    """Rebuild release status using complete item records and the sealed review chains."""
    production, structural, audit = concatenate(tables)
    rows = production["candidates"] + [r.row for r in repairs]
    primitive, grades, motion = confirmed_ratings(
        rows, packs, regions=regions, mask_at=mask_at
    )
    facts = _review_rows(production, structural)
    audited = {r["id"] for p in packs for r in p.primary.study.values()}
    require(
        set(audit) <= audited, "An audit round or the targeted sample is incomplete"
    )
    require(
        all(r.row["id"] in audited and r.parent_id in audited for r in repairs),
        "Missing original or child evidence",
    )
    held = group_holds(facts, grades, children=repairs) | group_holds(
        facts, primitive, children=repairs
    )
    hard_blocks = quarantine_neighbours(production, facts)
    held |= hard_blocks
    inv = build_inventory(
        production,
        structural,
        rows,
        grades,
        repairs=repairs,
        withheld_groups=held,
        approvals=approvals,
    )
    named = set()
    if clearances:
        possible = build_inventory(
            production,
            structural,
            rows,
            grades,
            repairs=repairs,
            withheld_groups=hard_blocks,
            approvals=approvals,
        )
        named = checked_clearances(
            clearances,
            inv,
            possible,
            grades,
            packs,
            regions or {},
            hard_blocks=hard_blocks,
        )
        original = {e.ident: e for e in possible.strict}
        inv = Inventory(
            tuple(original[e.ident] if e.ident in named else e for e in inv.entries)
        )
    strict = {e.ident for e in inv.strict}
    require(
        strict <= audited
        and all(
            e.rating == "K"
            and ((e.slot, e.task, e.group) not in held or e.ident in named)
            for e in inv.strict
        ),
        "Unreviewed entry or held component in strict output",
    )
    pilot = select_pilot(inv, limit=999)
    require(
        len(set(pilot)) == len(pilot) == min(999, len({e.unit for e in inv.strict})),
        "Pilot unit selection mismatch",
    )

    def count(sub):
        return distribution(sub, grades, audited, strict)

    groups = {t: [r for r in facts if r["task"] == t] for t in TASKS}
    slots = production["slots"]
    flow = []
    for state in slots:
        k = state["slot"]
        for t in TASKS:
            row = count([r for r in groups[t] if r["slot"] == k])
            recorded = state["tasks"][t]
            require(
                row["rows"] == recorded["candidates"]
                and recorded["raw"]
                == row["rows"] + recorded["duplicates"] + recorded["quarantined"],
                "Count check failed",
            )
            flow.append(
                dict(
                    slot=k,
                    task=t,
                    status=state["status"],
                    valid=None
                    if state["native"] is None
                    else state["native"][t]["valid"],
                    duplicates=recorded["duplicates"],
                    quarantined=recorded["quarantined"],
                    **row,
                )
            )
    summary = dict(
        positions=len(slots),
        status=dict(Counter(s["status"] for s in slots)),
        raw=len(production["raw"]),
        duplicates=len(production["duplicates"]),
        quarantine=len(production["quarantine"]),
        parent_counts=count(facts),
        tasked={t: count(items) for t, items in groups.items()},
        strata=flow,
        held_groups=len(held),
        audit={
            name: count([r for r in facts if audit.get(r["id"]) == name])
            for name in ("round_1", "round_2", "risk")
        },
        by_coverage={
            name: count([r for r in facts if r["timed"] == passed])
            for name, passed in (("pass", True), ("outside", False))
        },
        pilot=len(pilot),
        gap=max(0, 1000 - len({e.unit for e in inv.strict})),
        held_candidates=sum(
            _component(r) in held and r["id"] not in named for r in facts
        ),
        individual_clearances=len(named),
        variants=len(repairs),
        variant_K=sum(grades[k.row["id"]] == "K" for k in repairs),
        variant_strict=sum(e.kind != "parent" for e in inv.strict),
        strict_all=len(strict),
        strict_units=len({e.unit for e in inv.strict}),
    )
    return Ledger(
        production,
        structural,
        audit,
        primitive,
        grades,
        motion,
        held,
        inv,
        pilot,
        summary,
    )
