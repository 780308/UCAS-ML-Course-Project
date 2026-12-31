"""Independent clearance, proxy-space boundary and legal abstention tests."""

from datetime import timedelta
from hashlib import sha256

import pytest
import numpy as np
from course_r16_vlm import read_json, write_json
from course_r17_confirmation import (
    Clearance,
    subject_hash,
    confirmed_ratings,
    guarded_click,
    pixel_extent,
)
from course_r17_ledger import produce
from course_r17_export import make_repair
from course_r17_ratings import RatingPack, timestamp, visual_observation
from test_course_r17_ratings import SyntheticReview, motion_checks
from test_course_r17_ledger import fixture, registry
from test_course_r17_export import approval, qa
from test_course_r17_release import freeze, mask, source


def test_proxy_boundary_respects_display_geometry():
    rec = dict(target=[[0.1, 0.1, 0.3, 0.7]], rivals=[], unique=True)
    data = np.ones((720, 1280), dtype=bool)
    data[:, 255] = False
    first = [0.19999, 0.55]
    second = [0.20001, 0.55]
    assert pixel_extent(first, True) == pixel_extent(second, True)
    assert pixel_extent(first, False) != pixel_extent(second, False)
    for mark in [first, second]:
        assert guarded_click(0, mark, rec, data, proxy=True) == "mask_boundary"
    assert guarded_click(0, first, rec, data, proxy=False) == "mask_miss"
    assert guarded_click(0, second, rec, data, proxy=False) == "interior_mask"


def test_same_physical_target_in_all_views(tmp_path):
    row, pack = source(tmp_path)
    ref = freeze(tmp_path, row, pack)
    _, result, hits = confirmed_ratings(
        [row], [pack], regions={row["id"]: ref}, mask_at=mask
    )
    assert result[row["id"]] == "K"
    assert hits[row["id"]]["counts"] == dict(interior_mask=6, visual_interior=2)


def test_unconfirmed_alternate_keeps_uncertainty(tmp_path):
    review = SyntheticReview(tmp_path, ["T3"])
    row = review.rows["T3"]
    changes = {(stage, "T3"): dict(judgment="right") for stage in ("eight", "film")}
    first = review.pair(overrides=changes)
    marks = motion_checks([0, 128])
    marks["localizations"][0]["uniquely_identified"] = False
    changes["eight", "T3"]["observations"] = visual_observation(
        "Synthetic ambiguity", marks
    )
    second = review.pair("independent", overrides=changes)
    tech = review.technical(first, second, overrides={"T3": {"judgment": "right"}})
    pack = RatingPack(review.sources, first, second, tech)
    ref = freeze(tmp_path, row, pack)
    base, final, notes = confirmed_ratings(
        [row], [pack], regions={row["id"]: ref}, mask_at=mask
    )
    assert base[row["id"]] == "C"
    assert final[row["id"]] == "U"
    assert notes[row["id"]]["counts"] == {"independent_localizations_incomplete": 1}


def test_one_verified_repair_cannot_lift_unrelated_quarantine(tmp_path):
    study = SyntheticReview(tmp_path, ["T2"])
    video = study.rows["T2"]["video_path"]
    book = registry()
    book[0]["video_sha256"] = video.split("/")[1][:-4]
    original = qa("T2", "ambiguous", video=video)
    study.rows["T2"] = original
    batch = fixture([original], book=book)
    ambiguity = "Inapplicable: ambiguous referent"
    overrides = {
        (stage, "T2"): {
            "judgment": ambiguity,
            "observations": "Two plausible matching objects",
        }
        for stage in ("eight", "film")
    }
    a = study.pair(overrides=overrides)
    b = study.pair("independent", overrides=overrides)

    def defect(record):
        record["items"][original["id"]].update(
            status="inapplicable",
            judgment=ambiguity,
            checks={"affirmative_defect": True, "covers_required_scope": True},
        )

    old = RatingPack(study.sources, a, b, study.technical(a, b, amend=defect))
    repair = make_repair(original, "W2", role="a", attribute="red")
    witness = approval(original, repair)
    study.rows["T2"] = repair.row
    a = study.pair(reader="next-reader")
    b = study.pair("independent", reader="next-independent")
    proof = study.technical(a, b, amend=lambda t: t.update(auditor="new-tech"))
    child = RatingPack(study.sources, a, b, proof)
    key = repair.row["id"]
    first = produce([batch], [old, child], repairs=[repair], approvals=[witness])
    assert first.ratings == {key: "K", original["id"]: "X"}
    assert not first.inventory.strict
    stamp = timestamp(read_json(proof.record)["at"])
    review = {
        "id": key,
        "group": [1, "T2", "T2"],
        "reviewer": "fresh",
        "at": (stamp + timedelta(seconds=3)).isoformat(),
        "specific_clearance": True,
        "reason": "Synthetic review of only this supported variant",
        "reviewed": {
            key: dict(digest=subject_hash(repair.row, child, None), result="K"),
            original["id"]: dict(digest=subject_hash(original, old, None), result="X"),
        },
    }

    def rebuild(item, approved=True):
        path = tmp_path / (
            "external-" + str(len(list(tmp_path.glob("external-*")))) + ".json"
        )
        write_json(path, item)
        offer = Clearance(path, sha256(path.read_bytes()).hexdigest())
        return produce(
            [batch],
            [old, child],
            repairs=[repair],
            approvals=[witness] if approved else [],
            clearances=[offer],
        )

    er = rebuild(review)
    assert er.summary["variant_strict"] == er.summary["individual_clearances"] == 1
    assert er.pilot == [key] and er.summary["parent_counts"]["X"] == 1
    assert er.inventory.entries[0].disposition == "withheld"
    with pytest.raises(ValueError):
        rebuild(review, False)
    for alteration in (
        dict(reviewer="new-tech"),
        dict(id=original["id"]),
        dict(reviewed={}),
        dict(specific_clearance=False),
        dict(at=stamp.isoformat()),
        dict(group=[1, "T2", "other"]),
    ):
        with pytest.raises(ValueError):
            rebuild(review | alteration)
