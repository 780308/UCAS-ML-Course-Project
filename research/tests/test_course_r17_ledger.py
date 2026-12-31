"""Private-data-free, end-to-end flow checks including real synthetic review locks."""

from copy import deepcopy
from hashlib import sha256

import pytest
from course_r16_counts import TASKS, evidence
from course_r17_production import checked_batch, clean_m0, _registration, _review_rows
from course_r17_ratings import RatingPack
from course_r17_ledger import concatenate, produce, quarantine_neighbours
from test_course_r17_export import qa
from test_course_r17_ratings import SyntheticReview


def registry():
    return [
        dict(slot=n, video_sha256=sha256(str(n).encode()).hexdigest())
        for n in range(1, 63)
    ]


def fixture(records, book=None, n=1, missing=None):
    book = book or registry()
    pos = list(range((n - 1) * 5 + 1, min(n * 5 + 1, 63)))
    by_slot, pin = _registration(book, pos)
    entries = [(pos[0], row) for row in records]
    media = {i: "videos/" + digest + ".mp4" for i, digest in by_slot.items()}
    assert all(media[s] == r["video_path"] for s, r in entries)
    clean = clean_m0(entries)
    data = clean | dict(registry_sha256=pin, slots=[], raw=records)
    for i in pos:
        tasks = {}
        for task in TASKS:

            def count(rows):
                return sum(r["task"] == task for r in rows) if i == pos[0] else 0

            tasks[task] = dict(
                raw=count(records),
                candidates=count(clean["candidates"]),
                duplicates=count(clean["duplicates"]),
                quarantined=count(clean["quarantine"]),
            )
        if missing and i == pos[-1]:
            state = dict(slot=i, status=missing, native=None, tasks=tasks)
        else:
            native = {
                t: dict(selected=v["raw"], valid=v["raw"]) for t, v in tasks.items()
            }
            total = sum(q["valid"] for q in native.values())
            state = dict(
                slot=i,
                video=media[i],
                status="completed" if total else "zero",
                native=native,
                stock=dict(native=native),
                tasks=tasks,
                native_valid_total=total,
                cap_per_task=max(1, total),
            )
        data["slots"].append(state)
    facts = []
    for row in clean["candidates"]:
        timed, unit, _ = evidence(row)
        facts.append(
            dict(
                clip=row["video_path"],
                id=row["id"],
                unit=unit,
                timed=timed,
                task=row["task"],
                group=row["task"],
                grade="pass" if timed else "outside",
            )
        )
    return dict(
        registry=book,
        production=data,
        screening=dict(rows=facts),
        plan=checked_batch(book, data, facts),
    )


def test_full_private_grade_roundtrip_and_missing_audit(tmp_path):
    example = SyntheticReview(tmp_path, ["T2", "T4"])
    book = registry()
    for row in example.rows.values():
        row["metadata"]["timestamps_s"] = [i / 15 for i in row["metadata"]["frame_ids"]]
        book[0]["video_sha256"] = row["video_path"].split("/")[1][:-4]
    a = example.pair()
    b = example.pair("independent")
    tech = example.technical(a, b)
    pack = RatingPack(example.sources, a, b, tech)
    batch = fixture(list(example.rows.values()), book=book)
    with pytest.raises(ValueError, match="incomplete"):
        produce([batch], [])
    actual = produce([batch], [pack])
    assert actual.summary["strict_units"] == 2 and actual.summary["pilot"] == 2
    assert actual.summary["parent_counts"]["K"] == 2
    assert actual.summary["parent_counts"]["P"] == 0
    assert actual.summary["audit"]["round_1"]["K"] == 2
    assert actual.summary["gap"] == 998
    assert actual.summary["status"] == {"completed": 1, "zero": 4}
    assert len(actual.summary["strata"]) == 20
    assert {i["id"] for i in actual.structural} == set(actual.pilot)
    with pytest.raises(ValueError):
        produce([batch], [pack, pack])


def test_failure_is_unknown_zero_is_measured_and_last_batch_is_short():
    inputs = [
        fixture([], n=i, missing="failed" if i == 2 else None) for i in range(1, 14)
    ]
    result = produce(inputs, [])
    assert result.summary["status"] == {"zero": 61, "failed": 1}
    assert result.summary["positions"] == 62
    assert result.summary["gap"] == 1000
    assert len(result.summary["strata"]) == 248
    assert all(
        r["valid"] is None if r["slot"] == 10 else r["valid"] == 0
        for r in result.summary["strata"]
    )
    with pytest.raises(ValueError, match="order"):
        concatenate(inputs[1:])
    broken = deepcopy(inputs)
    broken[1]["production"]["slots"][-1]["native_valid_total"] = 0
    with pytest.raises(ValueError, match="failed slot"):
        concatenate(broken)
    broken = deepcopy(inputs)
    broken[-1]["registry"][-1]["video_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="Registry"):
        concatenate(broken)


def test_quarantine_neighbours_through_removed_bridge():
    source = "videos/" + registry()[0]["video_sha256"] + ".mp4"

    def motion(name, first):
        return qa("T3", name, video=source, frames=list(range(first, first + 46, 15)))

    survivor = motion("first", 0)
    bridge = motion("bridge", 45)
    conflict = bridge | {"id": "other", "answer": "left"}
    table = fixture([survivor, bridge, conflict, survivor])
    combined, screen, draw = concatenate([table])
    assert (
        len(draw) == 1
        and len(combined["quarantine"]) == 2
        and len(combined["duplicates"]) == 1
    )
    linked = quarantine_neighbours(combined, _review_rows(combined, screen))
    assert linked == {(1, "T3", "T3")}
    other = deepcopy(table)
    other["plan"]["audit"]["rounds"].reverse()
    with pytest.raises(ValueError, match="audit"):
        concatenate([other])


def test_disjoint_or_reordered_sources_cannot_share_group_or_id():
    book = registry()
    source = "videos/" + book[0]["video_sha256"] + ".mp4"
    separated = fixture(
        [
            qa("T3", "first", video=source, frames=[0, 15, 30, 45]),
            qa("T3", "second", video=source, frames=[105, 120, 135, 150]),
        ]
    )
    with pytest.raises(ValueError, match="components"):
        concatenate([separated])
    x = fixture([qa("T2", "reused", video=source)])
    y = fixture(
        [qa("T2", "reused", video="videos/" + book[5]["video_sha256"] + ".mp4")], n=2
    )
    with pytest.raises(ValueError, match="repeated|collision"):
        concatenate([x, y])
