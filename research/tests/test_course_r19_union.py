"""Synthetic controls for registered reserve admission and lexicographic search."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

import course_r19_union
from course_r19_optimization import optimize as original
from course_r19_supply import connected, unit
from course_r19_union import capacity, optimize


def inventory():
    return {}, {}, {}


def add(ledgers, name, task="T3", frames=None, risks=(), pair="continuous", **facts):
    frames = frames or [60, 75, 90, 105]
    settings = {
        "id": name, "source": 1, "task": task, "roles": [name],
        "unit": name, "group": name, "interval": [frames[0], frames[-1]],
        "held": False, "unknown": [], "timed": pair == "continuous",
        "risk": list(risks), "pair": pair,
    }
    if task == "T1":
        settings.update(roles=[name, "b"], distance={"stable": True})
    if task == "T2":
        settings["roles"] = [name, "b", "c"]
    ledgers[0][name] = settings | facts
    ledgers[1][name] = {"held": False, "decision": "P"}
    ledgers[2][name] = {
        "id": name, "task": task, "question": f"Question {name}",
        "video_path": "videos/example.mp4", "answer": "1.00" if task == "T1" else "forward",
        "metadata": {"frame_ids": frames, **({"value": 1.0} if task == "T1" else {})},
    }


def test_capacity_and_optimize_preserve_original_text_semantic_and_motion_conflicts():
    ledgers = inventory()
    for name, last in (("nested", 75), ("short", 60), ("long", 90)):
        add(ledgers, name, frames=list(range(0, last + 1, 15)), roles=["shared"])
    assert capacity(*ledgers, set(), set(), {"nested"}, set()) == 2
    assert set(optimize(*ledgers, set(), set(), {"nested"}, set(), 2)) == {"short", "long"}
    assert optimize(*ledgers, set(), set(), {"nested"}, set(), 2) == original(
        *ledgers, set(), set(), {"nested"}, 2,
    )
    add(ledgers, "new", "T2", [0], ("small_mask",))
    ledgers[2]["new"]["question"] = "  QUESTION\tLONG "
    assert capacity(*ledgers, set(), set(), set(), {"new"}) == 2
    ledgers[2]["new"]["question"] = "New evidence"
    add(ledgers, "same", "T2", [0], ("mask_overlap",), roles=ledgers[0]["new"]["roles"])
    assert capacity(*ledgers, set(), set(), set(), {"new", "same"}) == 3
    with pytest.raises(ValueError, match="integral optimum"):
        optimize(*ledgers, set(), set(), set(), {"new", "same"}, 4)


def test_reserve_count_before_unit_coverage_and_support():
    ledgers = inventory()
    add(ledgers, "base1", "T2", [0], unit="shared")
    add(ledgers, "base2", "T2", [0], unit="shared")
    add(ledgers, "new1", "T2", [0], ("small_mask",), unit="shared")
    add(ledgers, "new2", "T2", [0], ("small_mask",))
    add(ledgers, "new3", "T2", [0], ("mask_overlap",))
    reserve = {"new1", "new2", "new3"}
    supported = {"new1", "new3"}
    assert set(optimize(*ledgers, set(), set(), supported, reserve, 2)) == {"base1", "base2"}
    assert set(optimize(*ledgers, set(), set(), supported, reserve, 3)) == {"base1", "base2", "new3"}
    assert capacity(*ledgers, set(), set(), supported, reserve) == 5


def test_full_union_is_pure_and_all_four_registered_routes_are_available():
    ledgers = inventory()
    add(ledgers, "distance", "T1", [0], ("small_mask", "edge", "depth_tail"))
    add(ledgers, "quadrant", "T2", [0], ("small_mask", "mask_overlap", "edge"))
    add(ledgers, "interruption", "T3", risks=("edge",), pair="interrupted")
    add(ledgers, "boundary", "T3", list(range(330, 406, 15)), pair="boundary")
    reserve = set(ledgers[0])
    before = deepcopy(ledgers)
    assert capacity(*ledgers, set(), set(), set(), set()) == 0
    assert capacity(*ledgers, set(), set(), set(), reserve) == 4
    assert set(optimize(*ledgers, set(), set(), set(), reserve, 4)) == reserve
    assert ledgers == before


@pytest.mark.parametrize(
    "frames,pair,extras",
    [
        ([0, 15, 30, 45], "interrupted", {}),
        ([15, 30, 45, 60], "interrupted", {}),
        ([60, 75, 90, 105, 120, 135], "interrupted", {}),
        ([60, 75, 90, 105], "boundary", {}),
        ([330, 345, 360, 375, 390], "interrupted", {}),
        ([60, 76, 90, 105], "interrupted", {}),
        ([60, 75, 90, 105], "interrupted", {"interval": [45, 105]}),
        ([60, 75, 90, 105], "interrupted", {"timed": True}),
    ],
)
def test_rejects_wrong_original_clock_or_bracket(frames, pair, extras):
    ledgers = inventory()
    add(ledgers, "motion", frames=frames, pair=pair, **extras)
    with pytest.raises(ValueError, match="reserve ID"):
        capacity(*ledgers, set(), set(), set(), {"motion"})


@pytest.mark.parametrize("decision", ["U", "X", "C"])
def test_old_defective_or_unresolved_parents_cannot_be_approved(decision):
    ledgers = inventory()
    add(ledgers, "new", "T2", [0], ("small_mask",))
    ledgers[1]["new"]["decision"] = decision
    with pytest.raises(ValueError, match="reserve ID"):
        optimize(*ledgers, set(), set(), set(), {"new"}, 1)


def test_holds_unknowns_and_disallowed_geometry_flags_are_preserved():
    ledgers = inventory()
    add(ledgers, "new", "T2", [0], ("mask_overlap",))
    fact = ledgers[0]["new"]
    for blocked_units, blocked_groups in (({unit(fact)}, set()), (set(), {connected(fact)})):
        with pytest.raises(ValueError, match="reserve ID"):
            capacity(*ledgers, blocked_units, blocked_groups, set(), {"new"})
    for edits in ({"risk": ["small_mask", "lost_margin"]}, {"risk": ["mask_overlap", "changed_decision"]},
                  {"risk": ["edge"]}, {"unknown": ["missing"]}, {"held": True}):
        modified = deepcopy(ledgers)
        modified[0]["new"].update(edits)
        with pytest.raises(ValueError, match="reserve ID"):
            capacity(*modified, set(), set(), set(), {"new"})
    with pytest.raises(ValueError, match="set of approved"):
        capacity(*ledgers, set(), set(), set(), ["new"])


def test_requires_positive_raw_and_serialized_distance_on_both_arms():
    ledgers = inventory()
    add(ledgers, "base", "T1", [0])
    add(ledgers, "reserve", "T1", [15], ("small_mask",))
    assert capacity(*ledgers, set(), set(), set(), {"reserve"}) == 2
    for raw, answer in ((0.004, "0.00"), (0, "0.01"), (float("nan"), "1.00"), (1, "Infinity")):
        modified = deepcopy(ledgers)
        for question in modified[2].values():
            question["metadata"]["value"] = raw
            question["answer"] = answer
        assert capacity(*modified, set(), set(), set(), set()) == 0
        with pytest.raises(ValueError, match="reserve ID"):
            capacity(*modified, set(), set(), set(), {"reserve"})
    ledgers[0]["reserve"]["distance"]["stable"] = False
    with pytest.raises(ValueError, match="reserve ID"):
        capacity(*ledgers, set(), set(), set(), {"reserve"})


@pytest.mark.parametrize("result", [
    SimpleNamespace(success=True, status=0, x=[0.5], mip_gap=0),
    SimpleNamespace(success=True, status=0, x=[1.0], mip_gap=0.01),
    SimpleNamespace(success=True, status=0, x=[1.0], mip_gap=None),
])
def test_capacity_rejects_uncertified_solver_answers(monkeypatch, result):
    ledgers = inventory()
    add(ledgers, "base", "T2", [0])
    monkeypatch.setattr(course_r19_union, "milp", lambda *args, **kwargs: result)
    with pytest.raises(ValueError, match="integral optimum"):
        capacity(*ledgers, set(), set(), set(), set())
