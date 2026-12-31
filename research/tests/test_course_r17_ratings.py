"""Exercise the blind lock chain with synthetic rows and answer-free stand-ins."""

import json
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta
from hashlib import sha256

import course_r17_ratings as ratings
import pytest
from course_r15_reference import digest
from course_r16_blind import commitment, inventory, required, review_order
from course_r16_controls import seal_review
from course_r16_counts import ARMS
from course_r16_vlm import read_json, write_json
from test_course_r16_counts import row


class SyntheticReview:
    def __init__(self, path, tasks):
        self.path = path
        source_hash = sha256(b"synthetic-source-identity").hexdigest()
        name = f"videos/{source_hash}.mp4"
        self.sources = {
            name: {"path": str(path / "unopened-source"), "sha256": source_hash}
        }
        self.rows = {
            task: row(
                task,
                task,
                video=name,
                frames=[60, 75, 90, 105, 120] if task == "T3" else None,
                answer="1.25" if task == "T1" else None,
            )
            for task in tasks
        }
        self.number = 0

    def study(self, role, tasks):
        secret = (role + "-synthetic-assignment").encode()
        selected = {arm: [self.rows[t] for t in tasks] for arm in ARMS}
        return review_order(selected, self.sources, secret)

    def records(self, study, stage, overrides):
        result = []
        for alias, item in study.items():
            task = item["task"]
            checks = dict.fromkeys(ratings.VISUAL_CHECKS[task], True)
            if task == "T3":
                checks = motion_checks([0, 128] if stage == "eight" else [60, 120])
            answer = {
                "alias": alias,
                "status": "judged",
                "judgment": item["answer"],
                "observations": ratings.visual_observation(
                    "Synthetic observation", checks
                ),
                "reviewed_frames": required(item, stage),
            }
            answer.update(overrides.get((stage, task), {}))
            result.append(answer)
        return result

    def pair(
        self, role="primary", tasks=None, *, reader=None, overrides=None, study=None
    ):
        tasks = tuple(self.rows) if tasks is None else tasks
        reader = reader or role + "-reader"
        study = self.study(role, tasks) if study is None else study
        assignment = ratings.assignment_pin(role, reader, study, self.sources)
        private = self.path / ("pair-" + str(self.number))
        self.number += 1
        private.mkdir()
        pins = []
        locks = []
        prior = None
        for stage in ("eight", "film"):
            folder = private / stage
            folder.mkdir()
            # The legacy material manifest hashes these stand-ins during sealing.
            # No decoder, media file or real question is used.
            (folder / "synthetic.txt").write_text(stage, encoding="utf-8")
            materials = inventory(folder)
            returned = self.records(study, stage, overrides or {})
            ratings.validate_visual(study, stage, returned)
            previous = seal_review(
                study,
                self.sources,
                stage,
                folder,
                (commitment(study, self.sources), materials),
                returned,
                private / f"{stage}.json",
                prior,
            )
            prior = previous
            pins.append(materials)
            locks.append(previous)
        return ratings.ReviewPair(reader, study, assignment, *locks, tuple(pins))

    def technical(
        self, primary, independent=None, overrides=None, *, exclude=(), amend=None
    ):
        items = {}
        for task, source in self.rows.items():
            if task in exclude:
                continue
            checks = dict.fromkeys(ratings.TECHNICAL_CHECKS[task], True)
            if task == "T1":
                checks.update(
                    query_frame=0,
                    independent_scale={
                        "method": "measured_reference",
                        "evidence_sha256": "a" * 64,
                        "lower_m": "1.246",
                        "upper_m": "1.254",
                    },
                )
            elif task == "T2":
                checks.update(query_frame=0, ordered_roles=["a", "b", "c"])
            elif task == "T3":
                checks.update(eight_endpoints=[0, 128], film_endpoints=[60, 120])
            item = {
                "status": "judged",
                "judgment": source["answer"],
                "evidence_sha256": "b" * 64,
                "checks": checks,
            }
            if overrides and task in overrides:
                override = dict(overrides[task])
                item["checks"].update(override.pop("checks", {}))
                item.update(override)
            items[source["id"]] = item
        context = ratings.post_lock_context(self.sources, primary, independent)
        last = max(
            datetime.fromisoformat(read_json(pair.film[1])["at"])
            for pair in (primary, independent)
            if pair is not None
        )
        record = {
            "at": (last + timedelta(microseconds=1)).isoformat(),
            "context": context,
            "auditor": "tech",
            "items": items,
        }
        if amend is not None:
            amend(record)
        filename = self.path / ("technical-" + str(self.number) + ".json")
        self.number += 1
        write_json(filename, record)
        return ratings.TechnicalLock(filename, digest(filename))

    def reconcile(self, primary, independent=None, technical=None):
        return ratings.reconcile(self.sources, primary, independent, technical)


def abstention(unreviewed=False):
    item = {
        "status": "unreviewed" if unreviewed else "uncertain",
        "judgment": None,
        "observations": "Synthetic uncertainty",
    }
    if unreviewed:
        item["reviewed_frames"] = []
    return item


def motion_checks(endpoints):
    checks = dict.fromkeys(ratings.VISUAL_CHECKS["T3"], True)
    checks.update(
        endpoints=endpoints,
        localizations=[
            {
                "frame": frame,
                "point": [0.2 + position * 0.4, 0.6],
                "uniquely_identified": True,
                "clue": "Three silver caster wheels",
            }
            for position, frame in enumerate(endpoints)
        ],
        timing_evidence="Crosses the opening gate before it closes during the queried interval",
        outside_interval_excluded=True,
    )
    return checks


def test_full_chain_and_independent_subset(tmp_path):
    study = SyntheticReview(tmp_path, ("T1", "T2", "T3", "T4"))
    primary = study.pair()
    second = study.pair("independent", ("T1", "T3"))
    tech = study.technical(primary, second)
    result = study.reconcile(primary, second, tech)
    assert primary.study.keys().isdisjoint(second.study)
    assert {t: outcome["primary"] for t, outcome in result.items()} == dict.fromkeys(
        study.rows, "K"
    )
    assert {t: outcome["strict"] for t, outcome in result.items()} == {
        "T1": "K",
        "T2": "P",
        "T3": "K",
        "T4": "P",
    }
    assert result["T2"]["strict_reason"] == "independent_review_missing"
    assert all(not outcome["discrepancies"] for outcome in result.values())
    serialized = json.dumps(result)
    for item in study.rows.values():
        assert item["answer"] not in serialized
    assert "Synthetic observation" not in serialized


@pytest.mark.parametrize(
    "change, expected, reason",
    [
        (abstention(True), "P", "independent_review_incomplete"),
        (abstention(), "U", "independent_support_uncertain"),
        ({"judgment": "back-left"}, "U", "independent_disagreement"),
    ],
)
def test_secondary_incomplete_uncertain_or_conflicting(
    tmp_path, change, expected, reason
):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    second = study.pair("independent", overrides={("film", "T2"): change})
    tech = study.technical(primary, second)
    item = study.reconcile(primary, second, tech)["T2"]
    assert (item["primary"], item["strict"], item["strict_reason"]) == (
        "K",
        expected,
        reason,
    )
    if "back-left" == change["judgment"]:
        assert item["discrepancies"] == [
            "independent_views_differ",
            "readers_differ",
            "independent_technical_differ",
        ]


def test_incomplete_secondary_has_priority_over_conflicting_view(tmp_path):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    second = study.pair(
        "independent",
        overrides={
            ("eight", "T2"): {"judgment": "back-left"},
            ("film", "T2"): abstention(unreviewed=True),
        },
    )
    tech = study.technical(primary, second)
    outcome = study.reconcile(primary, second, tech)["T2"]
    assert (outcome["primary"], outcome["strict"], outcome["strict_reason"]) == (
        "K",
        "P",
        "independent_review_incomplete",
    )
    assert outcome["discrepancies"] == [
        "readers_differ",
        "independent_technical_differ",
    ]


def test_confirmed_alternative_and_visual_disagreement(tmp_path):
    study = SyntheticReview(tmp_path, ("T2",))
    answer = {"judgment": "back-right"}
    primary = study.pair(overrides={("eight", "T2"): answer, ("film", "T2"): answer})
    tech = study.technical(primary, overrides={"T2": answer})
    item = study.reconcile(primary, technical=tech)["T2"]
    assert item["primary"] == item["strict"] == "C"
    primary = study.pair(overrides={("film", "T2"): answer})
    tech = study.technical(primary, overrides={"T2": answer})
    item = study.reconcile(primary, technical=tech)["T2"]
    assert item["primary"] == item["strict"] == "U"
    assert item["primary_reason"] == "visual_disagreement"
    assert item["discrepancies"] == ["primary_views_differ", "primary_technical_differ"]


@pytest.mark.parametrize("stage", ("eight", "film"))
@pytest.mark.parametrize("unreviewed", (False, True))
def test_diagnostics_cannot_replace_visual_stage(tmp_path, stage, unreviewed):
    study = SyntheticReview(tmp_path, ("T3",))
    primary = study.pair(overrides={(stage, "T3"): abstention(unreviewed)})
    tech = study.technical(primary)
    item = study.reconcile(primary, technical=tech)["T3"]
    assert item["primary"] == item["strict"] == ("P" if unreviewed else "U")


def test_no_technical_review_is_pending(tmp_path):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    for technical in (None, study.technical(primary, exclude=("T2",))):
        item = study.reconcile(primary, technical=technical)["T2"]
        assert item["primary"] == item["strict"] == "P"
        assert item["primary_reason"] == "technical_review_missing"


@pytest.mark.parametrize("visual", ("uncertain", "support", "unreviewed"))
def test_motion_defect_needs_affirmative_evidence_and_can_be_film_only(
    tmp_path, visual
):
    study = SyntheticReview(tmp_path, ("T3",))
    defect = "Inapplicable: stationary object"
    overrides = {
        ("film", "T3"): {
            "judgment": defect,
            "observations": "Synthetic rigid landmark contact",
        }
    }
    if visual != "support":
        overrides["eight", "T3"] = abstention(visual == "unreviewed")
    primary = study.pair(overrides=overrides)
    tech_checks = {"affirmative_defect": True, "covers_required_scope": True}
    tech = study.technical(
        primary,
        overrides={
            "T3": {
                "status": "inapplicable",
                "judgment": defect,
                "checks": tech_checks,
            }
        },
        amend=lambda record: record["items"]["T3"].update(checks=tech_checks),
    )
    item = study.reconcile(primary, technical=tech)["T3"]
    assert (
        item["primary"]
        == item["strict"]
        == {"uncertain": "X", "support": "U", "unreviewed": "P"}[visual]
    )
    if visual == "uncertain":
        uncertified = {"affirmative_defect": False, "covers_required_scope": True}
        tech = study.technical(
            primary,
            overrides={
                "T3": {
                    "status": "inapplicable",
                    "judgment": defect,
                }
            },
            amend=lambda record: record["items"]["T3"].update(checks=uncertified),
        )
        assert study.reconcile(primary, technical=tech)["T3"]["strict"] == "U"


@pytest.mark.parametrize(
    "error", ("missing", "wide", "visual", "precision", "nonindependent")
)
def test_t1_requires_independent_scale_and_justified_precision(tmp_path, error):
    study = SyntheticReview(tmp_path, ("T1",))
    if error == "precision":
        with pytest.raises(ValueError, match="exact visual"):
            study.pair(overrides={("eight", "T1"): {"judgment": "1.250"}})
        return
    overrides = {}
    changes = {}
    if error == "visual":
        notes = ratings.visual_observation(
            "Scale unavailable",
            {
                "distinct_surfaces": True,
                "visible_scale": False,
                "query_time": True,
            },
        )
        overrides["eight", "T1"] = {"observations": notes}
    elif error == "missing":
        changes["independent_scale"] = None
    else:
        changes["independent_scale"] = {
            "method": "stock_depth"
            if error == "nonindependent"
            else "measured_reference",
            "evidence_sha256": "a" * 64,
            "lower_m": "1.24",
            "upper_m": "1.26",
        }
    primary = study.pair(overrides=overrides)
    tech = study.technical(primary, overrides={"T1": {"checks": changes}})
    if error == "nonindependent":
        with pytest.raises(ValueError, match="Independent scale"):
            study.reconcile(primary, technical=tech)
        return
    assert study.reconcile(primary, technical=tech)["T1"]["strict"] == "U"


@pytest.mark.parametrize(
    "task, checks",
    [
        ("T2", {"ordered_roles": ["b", "a", "c"]}),
        ("T2", {"stable_quadrant": False}),
        ("T3", {"eight_endpoints": [64, 128]}),
        ("T3", {"film_endpoints": [60, 119]}),
        ("T3", {"fixed_landmark": False}),
        ("T3", {"physical_identity": False}),
        ("T3", {"continuous_identity": False}),
        ("T3", {"whole_object_translation": False}),
        ("T3", {"visible_change": False}),
        ("T3", {"static_controls_checked": False}),
        ("T3", {"no_competing_trajectories": False}),
        ("T4", {"travel_not_rotation": False}),
        ("T4", {"intervening_turns": False}),
    ],
)
def test_failed_technical_checks_stay_uncertain(tmp_path, task, checks):
    study = SyntheticReview(tmp_path, (task,))
    primary = study.pair()
    tech = study.technical(primary, overrides={task: {"checks": checks}})
    item = study.reconcile(primary, technical=tech)[task]
    assert item["primary"] == item["strict"] == "U"
    assert item["primary_reason"] == "technical_checks_incomplete"


def test_visual_motion_endpoints_cannot_be_substituted(tmp_path):
    study = SyntheticReview(tmp_path, ("T3",))
    draft = motion_checks([64, 128])
    primary = study.pair(
        overrides={
            ("eight", "T3"): {
                "observations": ratings.visual_observation("Wrong visible times", draft)
            },
        }
    )
    tech = study.technical(primary)
    assert study.reconcile(primary, technical=tech)["T3"]["strict"] == "U"


@pytest.mark.parametrize(
    "error",
    ("map", "missing_film", "pin", "materials", "stage_swap", "prior", "folder"),
)
def test_reject_missing_wrong_or_mutated_blind_locks(tmp_path, error):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    if error == "map":
        changed = deepcopy(primary.study)
        next(iter(changed.values()))["question"] += " Uncommitted edit."
        primary = replace(primary, study=changed)
    elif error == "missing_film":
        primary = replace(primary, film=None)
    elif error == "pin":
        primary = replace(primary, film=(*primary.film[:2], "0" * 64))
    elif error == "materials":
        primary = replace(primary, materials=("0" * 64, primary.materials[1]))
    elif error == "stage_swap":
        primary = replace(
            primary,
            eight=primary.film,
            film=primary.eight,
            materials=primary.materials[::-1],
        )
    elif error == "prior":
        wrong_chain = study.pair()
        primary = replace(primary, film=wrong_chain.film)
    else:
        (primary.film[0] / "uncommitted.txt").write_text(
            "new synthetic file", encoding="utf-8"
        )
    with pytest.raises(ValueError):
        study.reconcile(primary)


@pytest.mark.parametrize("error", ("role", "reader", "alias", "changed_row"))
def test_reject_nonindependent_assignments(tmp_path, error):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    if error == "role":
        second = study.pair("primary", reader="other-reader")
    elif error == "reader":
        second = study.pair("independent", reader=primary.reader.upper())
    elif error == "alias":
        second = study.pair("independent", study=primary.study)
    else:
        changed = deepcopy(study.study("independent", ("T2",)))
        next(iter(changed.values()))["question"] = (
            "Another question at the same instant"
        )
        second = study.pair("independent", study=changed)
    with pytest.raises(ValueError):
        study.reconcile(primary, second)


@pytest.mark.parametrize(
    "error", ("before", "wrong_context", "wrong_pin", "unknown_row")
)
def test_reject_unpinned_or_premature_technical_association(tmp_path, error):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()

    def amend(record):
        if error == "before":
            record["at"] = read_json(primary.eight[1])["at"]
        elif error == "wrong_context":
            record["context"]["primary"]["film"] = "0" * 64
        elif error == "unknown_row":
            record["items"]["another-case"] = record["items"]["T2"]

    technical = study.technical(primary, amend=amend)
    if error == "wrong_pin":
        technical = replace(technical, pin="0" * 64)
    with pytest.raises(ValueError):
        study.reconcile(primary, technical=technical)


@pytest.mark.parametrize(
    "mode",
    (
        "no localization",
        "wrong frame",
        "nonunique",
        "no clue",
        "no point",
        "wrong point",
        "no timing",
        "copied timing",
        "not excluded",
    ),
)
@pytest.mark.parametrize("role", ("primary", "independent"))
def test_legal_motion_requires_dual_unique_localization_and_timing(
    tmp_path, mode, role
):
    study = SyntheticReview(tmp_path, ("T3",))
    checks = motion_checks([0, 128])
    if mode == "no localization":
        del checks["localizations"]
    elif mode == "wrong frame":
        checks["localizations"][1]["frame"] = 129
    elif mode == "nonunique":
        checks["localizations"][1]["uniquely_identified"] = False
    elif mode == "no clue":
        checks["localizations"][1]["clue"] = "   "
    elif mode == "no point":
        del checks["localizations"][1]["point"]
    elif mode == "wrong point":
        checks["localizations"][1]["point"] = [1.01, 0.5]
    elif mode == "no timing":
        del checks["timing_evidence"]
    elif mode == "copied timing":
        checks["timing_evidence"] = checks["localizations"][0]["clue"]
    else:
        checks["outside_interval_excluded"] = False
    overrides = {
        ("eight", "T3"): {
            "observations": ratings.visual_observation("Full synthetic review", checks)
        }
    }
    primary = study.pair(overrides=overrides if role == "primary" else None)
    second = study.pair(
        "independent", overrides=overrides if role == "independent" else None
    )
    tech = study.technical(primary, second)
    result = study.reconcile(primary, second, tech)["T3"]
    assert result["primary"] == ("U" if role == "primary" else "K")
    assert result["strict"] == "U"


@pytest.mark.parametrize("excluded", (False, True))
def test_no_in_window_motion_needs_affirmative_timing(tmp_path, excluded):
    study = SyntheticReview(tmp_path, ("T3",))
    study.rows["T3"]["metadata"]["frame_ids"] = [75, 90, 105, 120]
    eight, film = motion_checks([64, 128]), motion_checks([75, 120])
    eight["outside_interval_excluded"] = excluded
    overrides = {
        ("eight", "T3"): {
            "observations": ratings.visual_observation("Sparse time viewing", eight)
        },
        ("film", "T3"): {
            "observations": ratings.visual_observation("Film time viewing", film)
        },
    }
    primary = study.pair(overrides=overrides)
    second = study.pair("independent", overrides=overrides)
    tech = study.technical(
        primary,
        second,
        overrides={
            "T3": {
                "checks": {
                    "eight_endpoints": [64, 128],
                    "film_endpoints": [75, 120],
                }
            }
        },
    )
    assert study.reconcile(primary, second, tech)["T3"]["strict"] == (
        "K" if excluded else "U"
    )


@pytest.mark.parametrize(
    "missing",
    ("visible_change", "static_controls_checked", "no_competing_trajectories"),
)
def test_missing_motion_technical_checks_are_unresolved(tmp_path, missing):
    study = SyntheticReview(tmp_path, ("T3",))
    primary = study.pair()
    second = study.pair("independent")
    tech = study.technical(
        primary,
        second,
        amend=lambda record: record["items"]["T3"]["checks"].pop(missing),
    )
    assert study.reconcile(primary, second, tech)["T3"]["strict"] == "U"


def test_strict_adapter_routes_only_real_locked_outcomes(tmp_path):
    study = SyntheticReview(tmp_path, ("T2", "T4"))
    primary = study.pair(tasks=("T2",))
    second = study.pair("independent", tasks=("T2",))
    tech = study.technical(primary, second, exclude=("T4",))
    pack = ratings.RatingPack(study.sources, primary, second, tech)
    selected = {
        "M0": [study.rows["T2"]],
        "M1": [deepcopy(study.rows["T2"]), study.rows["T4"]],
        "M2": [],
    }
    assert ratings.strict_ratings(selected, [pack]) == {"T2": "K", "T4": "P"}
    assert ratings.strict_ratings(selected, []) == {"T2": "P", "T4": "P"}
    with pytest.raises(ValueError, match="pinned rating pack"):
        ratings.strict_ratings(selected, {"T2": "K"})
    with pytest.raises(ValueError, match="pinned rating pack"):
        ratings.strict_ratings(selected, [{"T2": "K"}])
    tech = study.technical(primary, exclude=("T4",))
    pending = ratings.RatingPack(study.sources, primary, technical=tech)
    assert study.reconcile(primary, technical=tech)["T2"]["primary"] == "K"
    assert ratings.strict_ratings(selected, [pending]) == {"T2": "P", "T4": "P"}


def test_strict_adapter_rejects_row_drift_and_overlapping_packs(tmp_path):
    study = SyntheticReview(tmp_path, ("T2",))
    primary = study.pair()
    pack = ratings.RatingPack(study.sources, primary)
    original = study.rows["T2"]
    changed = deepcopy(original)
    changed["metadata"]["object_ids"] = ["b", "a", "c"]
    with pytest.raises(ValueError, match="selected canonical record"):
        ratings.strict_ratings([changed], [pack])
    with pytest.raises(ValueError, match="selected canonical record"):
        ratings.strict_ratings([], [pack])
    with pytest.raises(ValueError, match="across arms"):
        ratings.strict_ratings({"M0": [original], "M1": [changed], "M2": []}, [])
    with pytest.raises(ValueError, match="Duplicate ID"):
        ratings.strict_ratings([original, deepcopy(original)], [])
    with pytest.raises(ValueError, match="aliases overlap"):
        ratings.strict_ratings([original], [pack, pack])
    renamed_study = {"a123456789012345": original}
    duplicate = ratings.RatingPack(study.sources, study.pair(study=renamed_study))
    with pytest.raises(ValueError, match="overlap on selected IDs"):
        ratings.strict_ratings([original], [pack, duplicate])


def test_production_child_rating_stays_bound_to_its_distinct_id_and_aliases(tmp_path):
    study = SyntheticReview(tmp_path, ("T2",))
    base = deepcopy(study.rows["T2"])
    base_study = study.study("primary", ("T2",))
    child = deepcopy(base)
    child.update(
        id="new-production-child", question="At this time, where is the red object?"
    )
    study.rows["T2"] = child
    primary = study.pair()
    independent = study.pair("independent")
    tech = study.technical(primary, independent)
    pack = ratings.RatingPack(study.sources, primary, independent, tech)
    assert base_study.keys().isdisjoint(primary.study)
    assert primary.study.keys().isdisjoint(independent.study)
    assert ratings.strict_ratings([base, child], [pack]) == {
        base["id"]: "P",
        child["id"]: "K",
    }
    with pytest.raises(ValueError, match="selected canonical record"):
        ratings.strict_ratings([base], [pack])
