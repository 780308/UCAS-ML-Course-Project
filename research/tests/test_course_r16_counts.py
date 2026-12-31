"""Synthetic accounting and parity checks for paired r16 generation."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from course_r16_counts import ARMS, TASKS, bundle, key, score, timing
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.generate import Samples


def row(ident, task="T1", video="videos/a.mp4", question=None,
        frames=None, targets=None, answer=None):
    default_targets = {
        "T1": ["a", "b"], "T2": ["a", "b", "c"], "T3": ["a"], "T4": [],
    }
    answers = {"T1": "1.0", "T2": "front-left", "T3": "forward", "T4": "straight"}
    return {
        "id": ident, "task": task, "video_path": video,
        "question": f"Question {ident}" if question is None else question,
        "answer": answers[task] if answer is None else answer,
        "answer_type": "numeric" if task == "T1" else "categorical",
        "metadata": {
            "frame_ids": frames if frames is not None else ([0, 15, 30, 45] if task in ("T3", "T4") else [0]),
            "object_ids": default_targets[task] if targets is None else targets,
        },
    }


def clip(slot, baseline=(), m1=(), m2=()):
    return {"slot": slot, "baseline": list(baseline), "M1": list(m1), "M2": list(m2)}


def pos(slot, block, source):
    return {"slot": slot, "block": block, "source": source}


def test_full_baseline_order_and_copies_preserved():
    baseline_a, baseline_b = row("b"), row("c", video="videos/b.mp4")
    added = row("a")
    entries = [clip(1, [baseline_a], [added], []), clip(3, [baseline_b])]
    original = deepcopy(entries)
    result = bundle(entries)
    assert [r["id"] for r in result["raw"]["M1"]] == ["b", "a", "c"]
    assert [r["id"] for r in result["raw"]["M2"]] == ["b", "c"]
    assert [r["id"] for r in result["selected"]["M1"]] == ["a", "b", "c"]
    assert result["flow"]["arms"]["M1"]["T1"]["selected_added"] == 1
    assert result["flow"]["slots"]["3"]["M1"]["T1"]["selected_baseline_rows"] == 1
    assert result["checksums"]["raw"]["M0"] == result["checksums"]["raw"]["M2"]
    result["raw"]["M1"][0]["metadata"]["frame_ids"].clear()
    assert entries == original
    assert result["raw"]["M0"] == [baseline_a, baseline_b]


def test_quarantine_cross_arm_bad_ids_questions_and_t4():
    baseline = row("baseline", question="Fixed")
    id_collision = {**baseline, "answer": "2.0"}
    text_collision = row("a", question="Fixed", targets=["x", "y"])
    shared = row("shared")
    rel1 = row("rel-a", question="Same proposal", targets=["m", "n"], answer="3.0")
    rel2 = row("rel-b", question="Same proposal", targets=["r", "s"], answer="3.0")
    reid1 = row("repeated", question="First repeated")
    reid2 = row("repeated", question="Second repeated")
    source = [
        clip(1, [baseline], [id_collision, text_collision, shared, shared, rel1, reid1],
             [rel2, reid2, shared, row("camera", task="T4")])
    ]
    result = bundle(source)
    assert result["raw"]["M1"] == result["raw"]["M2"] == [baseline, shared]
    assert result["flow"]["quarantine"]["M1"] == {
        "baseline_id_conflict": 1, "baseline_text_conflict": 1,
        "proposal_id_conflict": 1, "proposal_text_conflict": 1,
        "duplicate": 1, "t4_disallowed": 0,
    }
    assert result["flow"]["quarantine"]["M2"]["t4_disallowed"] == 1
    assert result["flow"]["quarantine"]["M2"]["proposal_text_conflict"] == 1
    with pytest.raises(ValueError, match="baseline"):
        bundle([clip(1, [baseline, id_collision])])


def teacher_rows(cap, n):
    full = Samples(QAConfig(max_samples_per_task=dict.fromkeys(TASKS, n)))
    limited = Samples(QAConfig(max_samples_per_task=dict.fromkeys(TASKS, cap)))
    for i in range(n):
        frame = 15 * i
        video = SimpleNamespace(
            video_digest="a" * 64, metadata_digest="b" * 64, video=Path("x.mp4"),
            frames={frame: SimpleNamespace(timestamp=float(i))},
        )
        for teacher in (full, limited):
            teacher.accept("T1", video, "1.0", [frame], ["a", "b"], {}, time=i, a="a", b="b")
    return full.records["T1"], sorted(limited.records["T1"], key=lambda r: r["id"])


def test_one_global_reservoir_matches_teacher_and_accounts_displacement():
    full, expected = teacher_rows(cap=5, n=12)
    result = bundle([clip(1, full[:6], full[6:])], cap=5)
    assert result["selected"]["M1"] == expected
    flow = result["flow"]["arms"]["M1"]["T1"]
    assert flow["raw"] == 12 and flow["raw_added"] == 6
    assert flow["selected"] == 5
    assert flow["displaced_baseline"] == flow["selected_added"] + flow["newly_sampled_baseline"]
    assert flow["selected_added"] > 0


def test_global_order_preserves_two_slots_and_no_independent_resampling():
    a = [row(f"first-{i}") for i in range(5)]
    b = [row(f"later-{i}", video="videos/b.mp4") for i in range(5)]
    full = bundle([clip(1, a), clip(2, b)], cap=2)
    assert len(full["raw"]["M0"]) == 10
    assert len(full["selected"]["M0"]) == 2


def test_unknown_shared_rows_cancel_and_missing_slots_stay_unknown():
    c = row("common")
    p = [pos(1, 1, c["video_path"]), pos(2, 2, None)]
    result = score(dict.fromkeys(ARMS, [c]), {}, p)
    assert result["registered_positions"] == 2 and result["positions_without_source"] == 1
    for contrast in result["contrasts"].values():
        assert contrast["lower"] == contrast["upper"] == 0
        assert contrast["shared_rows"] == 1
    assert result["arms"]["M0"]["ratings"]["P"] == 1
    assert result["positions"]["2"]["source_available"] is False
    assert result["all_sources_available"] is False
    assert all(c["lower_per_registered_position"] is None for c in result["contrasts"].values())
    assert all(c["upper_per_registered_position"] is None for c in result["contrasts"].values())
    assert result["tasks"]["T2"]["arms"]["M0"]["rows"] == 0
    assert c["video_path"] not in json.dumps(result)


def test_common_unknown_masks_unit_gain_even_when_new_question_is_K():
    shared, new = row("shared"), row("new")
    selected = {"M0": [shared], "M1": [shared, new], "M2": [shared]}
    positions = [pos(1, 1, shared["video_path"])]
    partial = score(selected, {"new": "K"}, positions)
    compared = partial["contrasts"]["M1-M0"]
    assert compared["observed_K_delta"] == 1
    assert (compared["lower"], compared["upper"]) == (0, 1)
    finished = score(selected, {"shared": "X", "new": "K"}, positions)
    assert finished["contrasts"]["M1-M0"]["lower"] == 1
    assert finished["contrasts"]["M2-M1"]["upper"] == -1


def test_distinct_K_units_and_positive_bounds_across_provisional_blocks():
    common = row("base", targets=["a", "c"])
    n1, n2 = row("n1"), row("n2", targets=["b", "a"])
    m2 = row("m2", video="videos/b.mp4")
    selected = {"M0": [common], "M1": [common, n1, n2], "M2": [common, n1, n2, m2]}
    ratings = {r["id"]: "K" for r in selected["M2"]}
    positions = [pos(1, 1, common["video_path"]), pos(2, 2, m2["video_path"])]
    scored = score(selected, ratings, positions)
    assert scored["arms"]["M2"]["K_units"] == 3 and scored["arms"]["M2"]["ratings"]["K"] == 4
    assert scored["contrasts"]["M2-M0"]["lower"] == 2
    assert scored["contrasts"]["M2-M0"]["positive_lower_bound_blocks"] == 2
    assert scored["all_sources_available"] is True
    assert scored["contrasts"]["M2-M0"]["lower_per_registered_position"] == 1.0
    assert scored["contrasts"]["M2-M0"]["upper_per_registered_position"] == 1.0
    assert scored["blocks"]["2"]["contrasts"]["M2-M1"]["lower"] == 1


def test_possible_displaced_K_reduces_net_lower_bound():
    hidden, new = row("hidden", targets=["c", "d"]), row("new")
    selected = {"M0": [hidden], "M1": [new], "M2": [hidden]}
    result = score(selected, {"new": "K"}, [pos(1, 1, new["video_path"])])
    compare = result["contrasts"]["M1-M0"]
    assert (compare["lower"], compare["upper"]) == (0, 1)
    assert compare["possible_losses"] == 1 and compare["confirmed_gains"] == 1


def test_motion_missing_side_is_separate_and_never_potential_K():
    miss = row("missing", task="T3", frames=[0, 15, 30, 45])
    selected = {"M0": [], "M1": [miss], "M2": []}
    positions = [pos(1, 1, miss["video_path"])]
    result = score(selected, {}, positions)
    assert result["arms"]["M1"]["missing_side_rows"] == 1
    assert result["arms"]["M1"]["possible_K_units"] == 0
    assert result["contrasts"]["M1-M0"]["upper"] == 0
    with pytest.raises(ValueError, match="endpoint"):
        score(selected, {"missing": "K"}, positions)


def test_temporal_evidence_unit_keys_and_T2_roles():
    assert timing("T1", [32], ["b", "a"], "x")[1] == key("x", "T1", ["a", "b"], 0)
    assert timing("T2", [60], ["b", "a", "c"], "x")[1] == key("x", "T2", ["b", "a", "c"], 64)
    for frames, ends in [
        ([0, 120], [0, 64]), ([15, 45], [0, 64]), ([15, 75], [0, 128]),
        ([390, 435], [384, 449]), ([0, 45], [None, 64]),
    ]:
        assert timing("T3", frames, ["a"], "x")[2][1] == ends


def test_timing_parity_with_original_when_available():
    source = pytest.importorskip("course_r12_screen")
    for start in range(0, 435, 15):
        for stop in range(start + 15, min(start + 120, 435) + 1, 15):
            assert timing("T3", [start, stop], ["x"], "v") == source.timing("T3", [start, stop], ["x"], "v")
    for task, targets in (("T1", ["b", "a"]), ("T2", ["b", "a", "c"]), ("T4", [])):
        for frame in range(450):
            assert timing(task, [frame], targets, "v") == source.timing(task, [frame], targets, "v")


def test_empty_results_do_not_claim_known_yield_for_unstarted_sources():
    bundle_result = bundle([], cap=0)
    result = score(bundle_result["selected"], {}, [pos(1, 1, None)])
    assert result["positions_without_source"] == 1
    assert result["contrasts"]["M2-M1"]["upper"] == 0
    assert result["bound_scope"] == "selected_rows_only"
    assert result["contrasts"]["M2-M1"]["positive_lower_bound_blocks"] == 0


def test_review_attaches_only_to_current_selected_rows():
    r = row("present")
    with pytest.raises(ValueError, match="unselected"):
        score(dict.fromkeys(ARMS, [r]), {"older": "K"}, [pos(1, 1, r["video_path"])])
    drift = deepcopy(r)
    drift["answer"] = "2.0"
    with pytest.raises(ValueError, match="differs"):
        score({"M0": [r], "M1": [drift], "M2": []}, {}, [pos(1, 1, r["video_path"])])
