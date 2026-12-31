"""Synthetic release gates with disjoint, pinned reader returns."""

from datetime import timedelta
from hashlib import sha256
import numpy as np
import pytest

from course_r16_vlm import read_json, write_json
from course_r17_ratings import RatingPack, timestamp, visual_observation
from course_r17_release import (
    Regions,
    checked_ratings,
    group_holds,
    item_context,
    motion_check,
    point_check,
)
from test_course_r17_ratings import SyntheticReview, motion_checks


def source(tmp_path, wrong=False):
    screen = SyntheticReview(tmp_path, ["T3"])
    primary = screen.pair()
    overrides = {}
    if wrong:
        checks = motion_checks([0, 128])
        checks["localizations"][0]["point"] = [0.98, 0.99]
        overrides[("eight", "T3")] = dict(
            observations=visual_observation("Displaced corner", checks)
        )
    other = screen.pair("independent", overrides=overrides)
    tech = screen.technical(primary, other)
    return screen.rows["T3"], RatingPack(screen.sources, primary, other, tech)


def freeze(tmp_path, row, pack, *, tweak=None):
    tech = read_json(pack.technical.record)
    records = [
        dict(
            frame=f,
            target=[[0.1, 0.5, 0.3, 0.7], [0.5, 0.5, 0.7, 0.7]],
            rivals=[[0.7, 0.7, 0.82, 0.82]],
            unique=True,
            note="A synthetic independent identity check",
        )
        for f in (0, 60, 120, 128)
    ]
    entry = dict(
        at=(timestamp(tech["at"]) + timedelta(seconds=1)).isoformat(),
        reader="independent-regions",
        independent_of_clicks=True,
        evidence_sha256="c" * 64,
        frames=records,
        context=item_context(row, pack),
    )
    if tweak is not None:
        tweak(entry)
    target = tmp_path / "regions.json"
    write_json(target, entry)
    return Regions(target, sha256(target.read_bytes()).hexdigest())


def mask(_, frame):
    assert frame in {0, 60, 120}
    return np.ones((720, 1280), dtype=bool)


def test_unchecked_claim_needs_regions(tmp_path):
    row, pack = source(tmp_path)
    ident = row["id"]
    assert checked_ratings([row], [])[1] == {ident: "P"}
    assert checked_ratings([row], [pack])[1] == {ident: "P"}
    proof = freeze(tmp_path, row, pack)
    raw, final, checks = checked_ratings(
        [row], [pack], regions={ident: proof}, mask_at=mask
    )
    assert raw == final == {ident: "K"}
    assert checks[ident]["counts"] == {"interior_mask": 6, "visual_interior": 2}
    with pytest.raises(ValueError):
        checked_ratings([row], [{ident: "K"}])
    with pytest.raises(ValueError):
        checked_ratings([row], [], regions={ident: proof}, mask_at=mask)


def test_opposed_corner_not_supported(tmp_path):
    row, pack = source(tmp_path, True)
    ident = row["id"]
    proof = freeze(tmp_path, row, pack)
    raw, final, hits = checked_ratings(
        [row], [pack], regions={ident: proof}, mask_at=mask
    )
    assert (
        raw[ident] == "K"
        and final[ident] == "U"
        and hits[ident]["counts"]["outside"] == 1
    )


@pytest.mark.parametrize("reason", ["absent", "rival", "miss", "identity"])
def test_blind_motion_localization_conflicts(tmp_path, reason):
    row, pack = source(tmp_path)

    def amend(entry):
        v = entry["frames"][0]
        if reason == "identity":
            v.update(unique=False, target=[])
        if reason == "rival":
            v["rivals"].append([0.1, 0.55, 0.25, 0.75])

    proof = freeze(tmp_path, row, pack, tweak=amend)

    def probe(row, f):
        pixels = mask(row, f)
        if reason == "absent" and f == 60:
            return None
        if reason == "miss" and f == 0:
            pixels[432, 256] = False
        return pixels

    assert motion_check(row, pack, proof, probe)[0] == "U"


@pytest.mark.parametrize(
    "problem",
    [
        "reader",
        "changed",
        "missing",
        "reversed",
        "premature",
        "prior_clicks",
        "oversized",
    ],
)
def test_separate_regions_are_bound(tmp_path, problem):
    row, pack = source(tmp_path)

    def amend(entry):
        if problem == "reader":
            entry["reader"] = pack.independent.reader
        if problem == "changed":
            entry["context"] = "e" * 64
        if problem == "missing":
            entry["frames"].pop()
        if problem == "reversed":
            entry["frames"].reverse()
        if problem == "premature":
            entry["at"] = "2000-01-01T00:00:00+08:00"
        if problem == "prior_clicks":
            entry["independent_of_clicks"] = False
        if problem == "oversized":
            entry["frames"][0]["target"][0][2] = 1.01

    proof = freeze(tmp_path, row, pack, tweak=amend)
    with pytest.raises(ValueError):
        motion_check(row, pack, proof, mask)


def test_offgrid_requires_independent_visual_interior():
    entry = dict(
        unique=True, target=[[0.2, 0.2, 0.4, 0.4]], rivals=[[0.3, 0.15, 0.6, 0.65]]
    )
    assert point_check(64, [0.25, 0.25], entry, None) == "visual_interior"
    assert point_check(64, [0.3, 0.25], entry, None) == "rival"
    assert point_check(64, [0.2, 0.25], entry, None) == "outside"
    with pytest.raises(ValueError):
        point_check(64, [0.25, 0.25], entry, mask(None, 60))
    with pytest.raises(ValueError):
        point_check(60, [0.25, 0.25], entry, np.ones((2, 2), dtype=bool))


def test_component_protection():
    facts = [dict(id=str(n), group=str(n // 2), task="T3", slot=2) for n in range(6)]
    grades = dict(zip("012345", "KXCPUK"))
    assert group_holds(facts, grades) == {(2, "T3", "0"), (2, "T3", "1")}
    with pytest.raises(ValueError):
        group_holds(facts[:-1], grades)
