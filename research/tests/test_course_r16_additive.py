"""Synthetic cases for additive grounding and matched model presentations."""

import json
from copy import deepcopy

import course_r16_additive as add
import pytest
from spatial_pipeline.qa.source import load_clip
from test_course_r15_reference import synthetic


def fixture(root, rival=True):
    synthetic(root, rival=rival)
    clip = load_clip(root / "metadata.json", root / "video.mp4")
    log = json.loads((root / "tracking.json").read_text())
    for t in log["tracks"]:
        t["discovery_frame_id"] = 0
        t["native_track_id"] = int(t["object_id"].split("_")[-1])
        t["observations"].append({"frame_id": 3})
    return clip, log


def vote(g):
    return dict(
        selected="C01",
        other="none",
        items=[
            [
                "C01",
                "physical",
                "yes",
                "yes",
                g["candidates"]["C01"]["times"],
                "round wheels project over the pavement",
            ],
            [
                "C02",
                "depiction",
                "no",
                "yes",
                g["candidates"]["C02"]["times"],
                "printed on a flat wall inside the frame",
            ],
        ],
    )


def test_teacher_pre_cap_and_one_resolvable_group(tmp_path):
    clip, log = fixture(tmp_path)
    result, selected = add.enumerate_rows(clip, log)
    assert result["baseline"] == selected == []
    assert result["opportunities"] == 2
    group = result["group"]
    assert group["phrase"] == "red car" and group["blocked"] == []
    assert len(group["candidates"]) == 2
    assert add.rank(group["phrase"], group["frames"]) == min(
        add.rank("red car", [t]) for t in [0, 15]
    )
    decision = add.decide(group, json.dumps(vote(group)))
    assert decision["reason"] == "proposed"
    rows = add.additions(group, decision)
    assert len(rows) == 1 and rows[0]["task"] == "T1"
    assert rows[0]["metadata"]["object_ids"][0] == decision["proposal"]
    assert "sam31_" not in add.prompt(group)


def test_preserve_pure_baseline(tmp_path):
    clip, log = fixture(tmp_path, rival=False)
    base, ordered, _, _ = add.run_arm([(clip, None)])
    result, selected = add.enumerate_rows(clip, log)
    assert result["group"] is None
    assert len(base) == 2 and base == result["baseline"]
    assert ordered == selected


@pytest.mark.parametrize(
    "mistake",
    [
        "two",
        "other",
        "order",
        "missing",
        "identity",
        "unknown",
        "weak",
        "wrong_time",
        "wrong_id",
        "truncated",
        "boolean_frame",
    ],
)
def test_reject_ambiguous_or_unproven(tmp_path, mistake):
    clip, log = fixture(tmp_path)
    g = add.enumerate_rows(clip, log)[0]["group"]
    v = deepcopy(vote(g))
    if mistake == "two":
        v["items"][1][1:3] = ["physical", "yes"]
    elif mistake == "other":
        v["other"] = "unknown"
    elif mistake == "order":
        v["items"].reverse()
    elif mistake == "missing":
        v["items"].pop()
    elif mistake == "identity":
        v["items"][0][3] = "no"
    elif mistake == "unknown":
        v["items"][1][1] = "unknown"
    elif mistake == "weak":
        v["items"][1][-1] = "unclear"
    elif mistake == "wrong_time":
        v["items"][1][-2] = [450]
    elif mistake == "wrong_id":
        v["selected"] = "C02"
    elif mistake == "boolean_frame":
        v["items"][1][-2][0] = False
    decision = add.decide(g, json.dumps(v), truncated=mistake == "truncated")
    assert not add.additions(g, decision)
    assert not add.decide(g, '{"items":[],"items":[]}')["proposal"]


def test_suppressed_cross_prompt_blocks(tmp_path):
    clip, log = fixture(tmp_path)
    log["concept_passes"].append(
        {"concept": "blue truck", "tracks_before_deduplication": 1}
    )
    log["duplicate_tracks"].append(
        dict(
            kept_object_id=clip.tracks[0].object_id,
            suppressed_object_id="sam31_03_00000",
            suppressed_concept="blue truck",
        )
    )
    group = add.enumerate_rows(clip, log)[0]["group"]
    assert "suppressed_rival" in group["blocked"]
    assert add.decide(group, json.dumps(vote(group)))["proposal"] is None


@pytest.mark.parametrize("suffix", ["b00000", "00000"])
def test_late_or_reverse_rival_and_missing_endpoint(tmp_path, suffix):
    clip, log = fixture(tmp_path)
    log["concept_passes"].append(
        {"concept": "blue vehicle", "tracks_before_deduplication": 1}
    )
    log["tracks"].append(
        dict(
            object_id="sam31_03_" + suffix,
            instance_prompt="blue vehicle",
            semantic_concept="blue vehicle",
            discovery_frame_id=45,
            observations=[{"frame_id": 12}],
        )
    )
    group = add.roster(log, "red car", (0, 15, 30, 45), {clip.tracks[0].object_id})
    assert "missing_endpoint" in group["blocked"]
    assert "missing_target_view" in group["blocked"]
    assert group["candidates"]["C03"]["times"] == [12]
    assert not group["candidates"]["C03"]["eligible"]
    assert add.decide(group, json.dumps(vote(group)))["proposal"] is None
    assert add.endpoints([30, 45, 60, 75]) == [0, 128]
    assert add.endpoints([0, 15, 30, 45, 60, 75]) == [0, 64]
    assert add.endpoints([405, 420, 435]) == [384, 449]


@pytest.mark.parametrize(
    "error",
    [
        "none",
        "missing",
        "neighbor",
        "wrong_id",
        "unseen",
        "generic",
        "invalid_center",
        "bool",
        "weak",
        "swapped",
    ],
)
def test_motion_requires_two_actual_localizations(tmp_path, error):
    _, log = fixture(tmp_path)
    for track in log["tracks"]:
        track["observations"] += [{"frame_id": i} for i in range(30, 76, 3)]
    g = add.roster(log, "red car", (30, 45, 60, 75), {log["tracks"][0]["object_id"]})
    assert g["fixed"] == [0, 128]
    assert 128 not in g["candidates"]["C01"]["times"]
    result = vote(g)
    result["ends"] = [
        [0, "C01", 180, 640, "same", "black door stripe beside stone bridge"],
        [128, "C01", 575, 520, "same", "black door stripe above curb beside bridge"],
    ]
    if error == "missing":
        del result["ends"]
    elif error == "neighbor":
        result["ends"][1][0] = 129
    elif error == "wrong_id":
        result["ends"][0][1] = "C02"
    elif error == "unseen":
        result["ends"][1][4] = "uncertain"
    elif error == "generic":
        result["ends"][0][5] = "it looks good"
    elif error == "invalid_center":
        result["ends"][1][2] = 1001
    elif error == "bool":
        result["ends"][1][2] = True
    elif error == "weak":
        result["items"][0][-1] = "it looks good"
    elif error == "swapped":
        result["ends"].reverse()
    assert bool(add.decide(g, json.dumps(result))["proposal"]) == (error == "none")


@pytest.mark.parametrize("error", ["anchor", "native", "name", "no_observation"])
def test_crosswalk_requires_real_native_and_geometry_match(tmp_path, error):
    clip, log = fixture(tmp_path)
    t = log["tracks"][0]
    if error == "anchor":
        log["concept_passes"][0]["anchor_native_ids"].clear()
    elif error == "native":
        t["native_track_id"] = 11
    elif error == "name":
        t["semantic_concept"] = "blue bird"
    else:
        t["observations"].pop(0)
    with pytest.raises(ValueError):
        add.enumerate_rows(clip, log)


def test_teacher_motion_is_additive_and_per_window(tmp_path):
    import numpy as np
    from spatial_pipeline.qa.source import Frame, Observation

    clip, log = fixture(tmp_path)
    frames = [30, 45, 60, 75]
    clip.frames = {
        t: Frame(t, t / 15, tmp_path / "depth.npy", np.eye(3), np.eye(4))
        for t in frames
    }
    clip.tracks = clip.tracks[:2]
    clip.visible = {t: [] for t in frames}
    for idx, track in enumerate(clip.tracks):
        mask = track.observations[0].mask
        track.observations = []
        for f in frames:
            x = f / 15 if idx == 0 else 0
            o = Observation(f, mask, np.array([x, 0, 5.0]))
            track.observations.append(o)
            clip.visible[f].append((track, o))
        log["tracks"][idx]["observations"].extend(
            {"frame_id": f} for f in range(30, 76, 3)
        )
    record, selected = add.enumerate_rows(clip, log)
    assert selected == record["baseline"] == []
    assert record["opportunities"] == record["opportunities_rows"] == 1
    g = record["group"]
    assert g["frames"] == frames and g["fixed"] == [0, 128]
    response = vote(g)
    assert add.decide(g, json.dumps(response))["proposal"] is None
    response["ends"] = [
        [0, "C01", 320, 410, "same", "red striped door beside stone bridge"],
        [128, "C01", 510, 410, "same", "red striped door near far bridge post"],
    ]
    decision = add.decide(g, json.dumps(response))
    rows = add.additions(g, decision)
    assert len(rows) == 1 and rows[0]["task"] == "T3"
    assert rows[0]["metadata"]["frame_ids"] == frames
    assert rows[0]["answer"] == "right"
    assert clip.tracks[0].reference_eligible is False


@pytest.mark.parametrize("invalid", [False, 0.0])
def test_native_id_type_is_strict(tmp_path, invalid):
    clip, log = fixture(tmp_path)
    log["tracks"][0]["native_track_id"] = invalid
    with pytest.raises(ValueError, match="Discovery anchor"):
        add.enumerate_rows(clip, log)
