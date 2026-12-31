"""Synthetic negative controls for evidence swaps, changed roles and lineage."""

from copy import deepcopy
from hashlib import sha256
import pytest
from PIL import Image

from course_r16_counts import canonical
from course_r16_vlm import read_json, write_json
from course_r17_corroboration import (
    evidence_map,
    hash_file,
    row_pins,
    verified_response,
    verify_locked,
)
from course_r17_export import make_repair
from test_course_r17_export import qa
from test_course_r17_ratings import SyntheticReview


def test_no_missing_or_duplicate_parents():
    parent = qa("T3", "object")
    a = make_repair(parent, "W1")
    b = make_repair(parent, "W2", role="a", attribute="green")
    ids = {"a" * 16: a.row}
    parents = {a.row["id"]: parent}
    assert len(row_pins([a.row], ids, parents, [a])) == 1
    with pytest.raises(ValueError, match="parent"):
        row_pins([a.row], ids, {}, [a])
    with pytest.raises(ValueError, match="parent"):
        row_pins(
            [a.row, b.row],
            ids | {"b" * 16: b.row},
            parents | {b.row["id"]: parent},
            [a, b],
        )
    forged = deepcopy(a)
    forged.row["question"] += " alternate"
    with pytest.raises(ValueError, match="wording"):
        row_pins([forged.row], {"a" * 16: forged.row}, parents, [forged])
    with pytest.raises(ValueError, match="substitution"):
        row_pins([a.row], {"a" * 16: forged.row}, parents, [a])


def sample(directory, rows, swapped=False):
    index = {}
    for n, (key, row) in enumerate(rows.items()):
        sub = directory / key
        sub.mkdir()
        meta = row["metadata"]
        roles = list(meta["object_ids"])
        if swapped:
            roles.reverse()
        write_json(
            sub / "summary.json",
            dict(
                task=row["task"],
                canonical_geometry_and_format_reproduced=True,
                geometry_frame_ids=meta["frame_ids"],
                geometry_timestamps_s=meta["timestamps_s"],
                role_to_track=dict(zip("ABC", roles)),
                panels=[dict(file="frames-01.png")],
            ),
        )
        Image.new("RGB", (32, 32), (n, 10, 9)).save(sub / "frames-01.png")
        files = {p.name: hash_file(p) for p in sub.iterdir()}
        index[key] = dict(
            task=row["task"],
            files=files,
            evidence_sha256=sha256(canonical(files)).hexdigest(),
        )
    write_json(directory / "index.json", dict(items=index, operators={"op": "pinned"}))
    return {k: v["evidence_sha256"] for k, v in index.items()}


@pytest.mark.parametrize("swapped", [True, False])
def test_authenticated_files_and_review_coverage(tmp_path, swapped):
    rows = {"0" * 16: qa("T2", "roles"), "1" * 16: qa("T4", "travel")}
    pins = {"op": "pinned"}
    external = sample(tmp_path, rows, swapped)
    if swapped:
        with pytest.raises(ValueError, match="roles"):
            evidence_map(tmp_path, pins, rows, external)
        return
    index = evidence_map(tmp_path, pins, rows, external)
    with pytest.raises(ValueError, match="changed or swapped"):
        evidence_map(
            tmp_path, pins, rows, dict(zip(rows, reversed(list(external.values()))))
        )
    form = {
        "token": "issue",
        "reviewed": True,
        "items": {
            k: dict(
                judgment=None,
                checks={},
                note="No conclusive synthetic evidence",
                seen=["frames-01.png"],
                wording_only=False,
                repair=None,
            )
            for k in rows
        },
    }
    assert len(verified_response(form, "issue", rows, index)) == 2
    bad = deepcopy(form)
    bad["items"]["0" * 16]["seen"] = []
    with pytest.raises(ValueError, match="Unreviewed"):
        verified_response(bad, "issue", rows, index)
    with pytest.raises(ValueError, match="token"):
        verified_response(form, "other", rows, index)
    (tmp_path / ("0" * 16) / "frames-01.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        evidence_map(tmp_path, pins, rows, external)


def test_per_item_lock_cannot_move_between_aliases(tmp_path):
    example = SyntheticReview(tmp_path, ["T2", "T4"])
    first = example.pair("primary")
    audit = example.pair("independent")
    receipt = example.technical(
        first, audit, overrides={"T2": {"evidence_sha256": "c" * 64}}
    )
    output = read_json(receipt.record)
    expected = {
        a: {"evidence_sha256": output["items"][row["id"]]["evidence_sha256"]}
        for a, row in first.study.items()
    }
    assert len(verify_locked(example.sources, first, audit, receipt, expected)) == 2
    with pytest.raises(ValueError, match="another item"):
        verify_locked(
            example.sources,
            first,
            audit,
            receipt,
            dict(zip(expected, reversed(list(expected.values())))),
        )


@pytest.mark.parametrize("kind", ["W1", "W2"])
def test_required_independent_wording_evidence(kind):
    alias = "a" * 16
    row = qa("T3", "synthetic")
    index = {alias: {"files": ["path.png", "summary.json"], "evidence_sha256": "a" * 64}}
    checks = {"affirmative_defect": True, "covers_required_scope": True}
    repair = dict(kind=kind, answer="left", evidence="Synthetic physical verification")
    if kind == "W2":
        repair.update(role="a", attribute="blue striped")
    decision = dict(
        judgment="Inapplicable: ambiguous referent", checks=checks, seen=["path.png"],
        note="Only a referent ambiguity was observed.", wording_only=True, repair=repair,
    )

    def inspect(item):
        return verified_response(
            dict(token="receipt", reviewed=True, items={alias: item}), "receipt", {alias: row}, index
        )

    assert len(inspect(decision)) == 1
    bad_proposals = [
        {k: value for k, value in repair.items() if k != field} for field in repair
    ] + [repair | {"answer": "other"}, repair | {"attribute": "left"}]
    for invalid in bad_proposals:
        with pytest.raises(ValueError):
            inspect(decision | {"repair": invalid})
    for field in checks:
        with pytest.raises(ValueError, match="wording"):
            inspect(decision | {"checks": checks | {field: False}})
