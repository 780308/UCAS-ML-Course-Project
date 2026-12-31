"""Post-collection safeguards for the frozen point schema and group quarantine.

Collection keeps the original receipt format and artifact hashes. This module
can only require additional evidence at adjudication. The unadjusted decisions
remain in the private ledger.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

from course_r16_counts import canonical
from course_r17_ratings import locked_json, timestamp, verified_reviews
from course_r17_release import (
    _clicks,
    checked_ratings,
    item_context,
    point_check,
    region_map,
    require,
)


def pixel_extent(point, proxy):
    """Cover each native cell geometrically overlapping one displayed pixel.

    This is a conservative geometric mask check. It does not invert a resize
    kernel or assert support for the color information outside that cell.
    """
    display = (684, 384) if proxy else (1280, 720)
    result = []
    for value, shown, size in zip(point, display, (1280, 720), strict=True):
        require(type(value) in (int, float) and 0 <= value <= 1, "Invalid coordinate")
        i = min(math.floor(value * shown), shown - 1)
        result.append(slice(i * size // shown, ((i + 1) * size + shown - 1) // shown))
    return result[1], result[0]


def guarded_click(frame, point, entry, mask, *, proxy):
    status = point_check(frame, point, entry, mask)
    if status in ("interior_mask", "mask_miss") and proxy:
        area = mask[pixel_extent(point, True)]
        if area.any() and not area.all():
            return "mask_boundary"
    return status


def confirmed_ratings(selected, packs, *, regions=None, mask_at=None):
    """Require dual full-stage presence for all proposed motion support, including C."""
    raw, final, checks = checked_ratings(selected, packs)
    refs = {} if regions is None else regions
    require(set(refs) <= set(checks), "Unexpected region subject")
    people = {}
    in_use = set()
    for pack in packs:
        tech = locked_json(pack.technical.record, pack.technical.pin)
        in_use.update(
            r.casefold()
            for r in (pack.primary.reader, pack.independent.reader, tech["auditor"])
        )
    for n, pack in enumerate(packs):
        rows = {
            row["id"]: row for row in pack.primary.study.values() if row["id"] in refs
        }
        if not rows:
            continue
        _, _, first, second = verified_reviews(
            pack.sources, pack.primary, pack.independent
        )
        for ident, row in rows.items():
            ref = refs[ident]
            by_frame = region_map(row, pack, ref)
            loc = locked_json(ref.record, ref.pin)["reader"].casefold()
            require(
                loc not in in_use and people.setdefault(loc, n) == n,
                "Reused region context",
            )
            findings = first[ident] + second[ident]
            if not all(
                f.state == "A" and f.judgment == findings[0].judgment for f in findings
            ):
                final[ident] = "U"
                checks[ident] = dict(
                    status="U", counts={"independent_localizations_incomplete": 1}
                )
                continue
            marks = Counter()
            cache = {}
            for pair in (pack.primary, pack.independent):
                for stage, frame, point in _clicks(row, pair):
                    if frame not in cache:
                        if frame % 3 == 0:
                            require(callable(mask_at), "Exact mask lookup required")
                            cache[frame] = mask_at(row, frame)
                        else:
                            cache[frame] = None
                    tag = guarded_click(
                        frame, point, by_frame[frame], cache[frame], proxy=stage == 0
                    )
                    marks[tag] += 1
            require(sum(marks.values()) == 8, "Incomplete dual localization count")
            passed = set(marks) <= {"interior_mask", "visual_interior"}
            final[ident] = raw[ident] if passed else "U"
            checks[ident] = dict(
                status="confirmed" if passed else "U", counts=dict(marks)
            )
    return raw, final, checks


@dataclass(frozen=True)
class Clearance:
    """Reference to a private, reviewer-authorized, item-specific exception to a group hold."""

    path: Path
    pin: str


def subject_hash(row, pack, ref):
    return sha256(
        canonical([item_context(row, pack), ref.pin if ref else None])
    ).hexdigest()


def checked_clearances(
    requests, inventory, candidates, grades, packs, regions, *, hard_blocks
):
    """Only the named variant may pass after complete review of its component.

    The external authority authenticates the actual independent reviewer,
    receipts and source eligibility. Raw source conflicts cannot be lifted.
    """
    if not requests:
        return set()
    all_entries = {e.ident: e for e in inventory.entries}
    independently_passed = {e.ident for e in candidates.strict}
    papers = {}
    readers = set()
    at = {}
    for pack in packs:
        tech = locked_json(pack.technical.record, pack.technical.pin)
        readers.update(
            v.casefold()
            for v in (pack.primary.reader, pack.independent.reader, tech["auditor"])
        )
        for row in pack.primary.study.values():
            key = row["id"]
            ref = regions.get(key)
            stamp = timestamp(tech["at"])
            if ref:
                note = locked_json(ref.record, ref.pin)
                readers.add(note["reader"].casefold())
                stamp = max(stamp, timestamp(note["at"]))
            papers[key] = subject_hash(row, pack, ref)
            at[key] = stamp
    result = set()
    for credit in requests:
        require(isinstance(credit, Clearance), "Missing clearance evidence")
        rec = locked_json(credit.path, credit.pin)
        key = rec["id"]
        require(
            key in independently_passed
            and key not in result
            and key in all_entries
            and all_entries[key].disposition == "withheld"
            and grades[key] == "K",
            "Ineligible subject",
        )
        case = all_entries[key]
        group = (case.slot, case.task, case.group)
        require(
            group not in hard_blocks and list(group) == rec["group"], "Ineligible group"
        )
        members = [
            e.ident for e in inventory.entries if (e.slot, e.task, e.group) == group
        ]
        require(
            all(i in papers and grades[i] != "P" for i in members),
            "Uninspected component member",
        )
        require(
            set(rec)
            == {
                "id",
                "group",
                "reviewer",
                "at",
                "reviewed",
                "specific_clearance",
                "reason",
            }
            and rec["reviewer"].strip()
            and rec["reviewer"].casefold() not in readers
            and rec["reviewed"]
            == {i: {"digest": papers[i], "result": grades[i]} for i in members}
            and rec["specific_clearance"] is True
            and rec["reason"].strip()
            and timestamp(rec["at"]) > max(at[i] for i in members),
            "Incomplete per-member decision",
        )
        result.add(key)
    return result
