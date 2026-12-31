"""Conservative item-level release decisions from authenticated post-lock packs.

The caller verifies the source bytes, the isolated display ledger and the
independent region freeze. Raw reader decisions are never edited here.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from course_r16_counts import canonical
from course_r16_vlm import unique_keys
from course_r17_ratings import (
    HEX,
    RatingPack,
    dual_localization,
    locked_json,
    matched,
    motion_endpoints,
    strict_ratings,
    timestamp,
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Regions:
    """The pin must come from the external freeze before comparing clicks."""

    record: Path
    pin: str


def item_context(row, pack):
    """Bind the mapping to both original visual returns and technical corroboration."""
    return sha256(
        canonical(
            [
                row,
                pack.primary.assignment,
                pack.primary.eight[2],
                pack.primary.film[2],
                pack.independent.assignment,
                pack.independent.eight[2],
                pack.independent.film[2],
                pack.technical.pin,
            ]
        )
    ).hexdigest()


def rectangle(rect):
    return (
        type(rect) is list
        and len(rect) == 4
        and all(type(x) in (float, int) and 0 <= x <= 1 for x in rect)
        and rect[0] < rect[2]
        and rect[1] < rect[3]
    )


def inside(point, box, *, inclusive=False):
    x, y = point
    a, b, c, d = box
    if inclusive:
        return a <= x <= c and b <= y <= d
    return a < x < c and b < y < d


def region_map(row, pack, ref):
    """Verify precise frames, a separate reviewer and pre-comparison data binding."""
    require(isinstance(ref, Regions), "Expected a separate region freeze")
    doc = locked_json(ref.record, ref.pin)
    tech = locked_json(pack.technical.record, pack.technical.pin)
    forbidden = {
        v.casefold()
        for v in [pack.primary.reader, pack.independent.reader, tech["auditor"]]
    }
    require(
        set(doc)
        == {
            "context",
            "reader",
            "at",
            "independent_of_clicks",
            "frames",
            "evidence_sha256",
        }
        and doc["context"] == item_context(row, pack)
        and type(doc["reader"]) is str
        and doc["reader"].strip()
        and doc["reader"].casefold() not in forbidden
        and doc["independent_of_clicks"] is True
        and matched(HEX, doc["evidence_sha256"])
        and timestamp(doc["at"]) > timestamp(tech["at"]),
        "Untrusted or premature motion identity check",
    )
    eight, dense = motion_endpoints(row)
    require(None not in eight and type(doc["frames"]) is list, "Missing endpoint")
    records = {}
    for entry in doc["frames"]:
        require(
            set(entry) == {"frame", "target", "rivals", "unique", "note"}
            and type(entry["frame"]) is int
            and entry["frame"] not in records
            and type(entry["unique"]) is bool
            and type(entry["note"]) is str
            and entry["note"].strip()
            and all(
                type(entry[k]) is list and all(rectangle(r) for r in entry[k])
                for k in ("target", "rivals")
            )
            and bool(entry["target"]) == entry["unique"],
            "Invalid or incomplete independent region",
        )
        records[entry["frame"]] = entry
    require(list(records) == sorted(set(eight + dense)), "Wrong motion frame")
    return records


def _clicks(row, pair):
    (key,) = [a for a, r in pair.study.items() if r["id"] == row["id"]]
    for stage, (lock, required) in enumerate(
        zip((pair.eight, pair.film), motion_endpoints(row), strict=True)
    ):
        record = locked_json(lock[1], lock[2])
        (item,) = [v for v in record["answers"] if v["alias"] == key]
        if item["status"] != "judged":
            return
        raw = json.loads(item["observations"], object_pairs_hook=unique_keys)
        marks = raw["checks"].get("localizations")
        require(dual_localization(marks, required), "Invalid endpoint localization")
        for mark in marks:
            yield stage, mark["frame"], mark["point"]


def point_check(frame, point, entry, mask):
    """Use exact native pixel membership only when that frame was tracked."""
    if not entry["unique"]:
        return "ambiguous"
    if any(inside(point, b, inclusive=True) for b in entry["rivals"]):
        return "rival"
    if not any(inside(point, b) for b in entry["target"]):
        return "outside"
    if frame % 3:
        require(mask is None, "Unexpected off-grid mask")
        return "visual_interior"
    if mask is None:
        return "no_exact_mask"
    require(
        isinstance(mask, np.ndarray)
        and mask.dtype == np.bool_
        and mask.shape == (720, 1280)
        and mask.any(),
        "Invalid native mask",
    )
    h, w = mask.shape
    x, y = [
        min(size - 1, math.floor(v * size))
        for v, size in zip(point, (w, h), strict=True)
    ]
    return "interior_mask" if mask[y, x] else "mask_miss"


def motion_check(row, pack, ref, mask_at):
    """Preserve missing checks and conflicts separately, including shared endpoints."""
    if ref is None:
        return "P", {"region_check_not_performed": 1}
    regions = region_map(row, pack, ref)
    states = Counter()
    masks = {}
    for pair in (pack.primary, pack.independent):
        marks = list(_clicks(row, pair))
        if len(marks) != 4:
            return "U", {"independent_localizations_incomplete": 1}
        for _, frame, point in marks:
            if frame not in masks:
                masks[frame] = mask_at(row, frame) if frame % 3 == 0 else None
            states[point_check(frame, point, regions[frame], masks[frame])] += 1
    return (
        "confirmed" if set(states) <= {"interior_mask", "visual_interior"} else "U"
    ), dict(states)


def checked_ratings(selected, packs, *, regions=None, mask_at=None):
    """Recompute rather than import an outcome table. Only downgrade the raw decision."""
    require(
        all(isinstance(p, RatingPack) and p.independent and p.technical for p in packs),
        "Missing dual review or technical lock",
    )
    raw = strict_ratings(selected, packs)
    final = dict(raw)
    regions = {} if regions is None else regions
    pending, checked, readers = {}, {}, set()
    for pack in packs:
        tech = locked_json(pack.technical.record, pack.technical.pin)
        rows = {r["id"]: r for r in pack.primary.study.values()}
        require(
            set(tech["items"])
            == set(rows)
            == {v["id"] for v in pack.independent.study.values()},
            "Unequal pack coverage",
        )
        agents = [
            r.casefold()
            for r in (pack.primary.reader, pack.independent.reader, tech["auditor"])
        ]
        require(
            len(set(agents)) == 3 and readers.isdisjoint(agents),
            "A review context was reused",
        )
        readers.update(agents)
        for ident, row in rows.items():
            if raw[ident] not in {"K", "C"}:
                continue
            require(row["task"] != "T1", "No independent metric anchor in this study")
            if row["task"] == "T3":
                pending[ident] = (row, pack)
    require(set(regions) <= set(pending), "Unexpected approval")
    for ident, (row, pack) in pending.items():
        status, hits = motion_check(row, pack, regions.get(ident), mask_at)
        checked[ident] = dict(status=status, counts=hits)
        if status != "confirmed":
            final[ident] = status
    return raw, final, checked


def group_holds(facts, ratings, *, children=()):
    """Quarantine the connected component of any confirmed defect or alternate."""
    groups = {r["id"]: (r["slot"], r["task"], r["group"]) for r in facts}
    require(len(groups) == len(facts), "Repeated parent")
    for repair in children:
        ident = repair.row["id"]
        require(repair.parent_id in groups and ident not in groups, "Unknown lineage")
        groups[ident] = groups[repair.parent_id]
    require(groups.keys() == ratings.keys(), "Missing release grade")
    return {groups[i] for i, grade in ratings.items() if grade in ("C", "X")}
