"""Synthetic controls for weak membership, strict review and archive checks."""

from copy import deepcopy

import pytest

from course_r19_supply import (
    connected, diversity, draw, eligible, meaning, select, silver_path, unit, verify_rows,
)


def data(n=10):
    ids = [str(i) for i in range(n)]
    facts = {k: dict(id=k, source=1, task="T3", roles=["a"], unit=k, group="g",
                     interval=[15*i, 15*i+30], held=False, unknown=[], timed=True,
                     risk=[], pair="continuous") for i, k in enumerate(ids)}
    states = {k: dict(held=False, decision="P", automatic=True) for k in ids}
    rows = {k: dict(id=k, task="T3", question="Ask " + k, answer="test",
                    video_path="videos/"+"a"*64+".mp4") for k in ids}
    return facts, states, rows


def test_decisions_and_blocks():
    f, s, q = data()
    assert eligible(f["0"], s["0"])
    for change in (dict(held=True), dict(decision="U"), dict(decision="C"), dict(decision="X")):
        assert not eligible(f["0"], {**s["0"], **change})
    for change in (dict(held=True), dict(unknown=["depth"]), dict(risk=["mask_overlap"]),
                   dict(risk=["lost_margin"]), dict(pair="boundary"), dict(pair="no_pair"),
                   dict(pair="interrupted"), dict(risk=["small_mask"]), dict(risk=["nonpositive"])):
        assert not eligible({**f["0"], **change}, s["0"])
    assert "0" not in select(f, s, q, {unit(f["0"])}, set(), set(), 9)
    with pytest.raises(ValueError):
        select(f, s, q, set(), {connected(f["0"])}, set(), 1)


def test_reuse_and_no_padding():
    f, s, q = data()
    f["1"]["unit"] = "0"
    chosen = select(f, s, q, set(), set(), {"0"}, 9)
    assert len({unit(f[k]) for k in chosen}) == 9 and "0" in chosen
    assert len(select(f, s, q, set(), set(), set(), 10)) == 10
    q["1"]["question"] = " ASK   0 "
    with pytest.raises(ValueError):
        select(f, s, q, set(), set(), set(), 10)
    q["1"]["question"] = "other"
    f["1"]["interval"] = [0, 30]
    with pytest.raises(ValueError):
        select(f, s, q, set(), set(), set(), 10)
    assert diversity((0, 75), (0, 60)) == 0.8
    f["1"]["interval"] = [0, 75]
    f["0"]["interval"] = [0, 60]
    with pytest.raises(ValueError):
        select(f, s, q, set(), set(), set(), 10)


def test_ordered_role_and_different_frames():
    f = data()[0]["0"]
    for t in ("T1", "T2"):
        a = dict(f, task=t, roles=["a", "b"] if t == "T1" else ["a", "b", "c"])
        b = dict(a, roles=a["roles"][::-1])
        assert (meaning(a) == meaning(b)) == (t == "T1")
        assert meaning(a) != meaning(dict(a, interval=[15, 15]))


def test_four_reads_and_technical_gate():
    f, s, _ = data()
    row = dict(f["1"], task="T4")
    votes = dict.fromkeys(["eight1", "eight2", "film1", "film2"], "straight")
    assert silver_path(row, s["1"], False, True, votes, "straight")
    for seen, verified, result in [(True, True, votes), (False, False, votes),
                                    (False, True, {}), (False, True, dict(votes, film2="gap"))]:
        assert not silver_path(row, s["1"], seen, verified, result, "straight")
    assert not silver_path(row, dict(s["1"], decision="K"), False, True, votes, "straight")
    assert not silver_path(row, s["1"], False, True, votes, "u-turn")


def test_seed_and_export():
    f, _, q = data(1000)
    panels = draw(list(q), f)
    assert panels == draw(list(reversed(q)), f)
    assert len(set(panels["random"])) == 60 and len(set(panels["risk"])) == 20
    assert set(panels["risk"]).isdisjoint(panels["random"])
    with pytest.raises(ValueError):
        draw(list(q)[1:], f)
    records = list(q.values())
    rows = [dict(messages=[dict(role="user", content="<video>" + r["question"]),
                           dict(role="assistant", content=r["answer"])], videos=[r["video_path"]])
            for r in records]
    man = dict(samples=1000, selected_qa_ids=list(q), video_sha256={records[0]["video_path"]: "a"*64},
               task_distribution={"T3": 1000}, unique_videos=1)
    verify_rows(records, rows, man)
    for edit in [lambda r: r[0]["messages"][1].update(content="changed"),
                 lambda r: r[2]["videos"].append("../other"), lambda r: r.reverse()]:
        modified = deepcopy(rows)
        edit(modified)
        with pytest.raises(ValueError):
            verify_rows(records, modified, man)
    with pytest.raises(ValueError):
        verify_rows(records, rows, dict(man, selected_qa_ids=["z"]*1000))


def test_short_views_have_no_native_control_unit():
    from course_r19_screen import screen
    ids = "0123"
    prompts = {k: {"task": "T1" if k < "2" else "T2"} for k in ids}
    roles = [["a", "b"], ["c", "b"], ["a", "b", "c"], ["b", "c", "a"]]
    keys = {k: dict(arms=["G2"], evidence_unit=None, slot=2,
                    parent_key=["clip", prompts[k]["task"], role, [90]])
            for k, role in zip(ids, roles)}
    votes = dict(zip(ids, ["localized", "localized", "gap", "gap"]))
    r = screen(keys, prompts, votes, "G2")
    assert r["contexts"] == 3 and r["matched_or_localized_contexts"] == 2
    assert r["matched_or_localized_clips"] == 1
    with pytest.raises(ValueError):
        screen(keys, prompts, {}, "G2")


def test_one_second_reversal_between_positive_two_second_steps():
    import numpy as np
    from course_r19_path import progressive, path_control
    poses = np.repeat(np.eye(4)[None], 30, axis=0)
    poses[:, 2, 3] = np.arange(30)
    assert path_control(poses, "straight")
    for moved in (11, 12, 29):
        copy = poses.copy()
        copy[moved, 2, 3] -= 1.1
        assert (np.diff(copy[::2, 2, 3]) > 0).all()
        assert not progressive(copy[:, [0, 2], 3])
        assert not path_control(copy, "straight")
    with pytest.raises(ValueError):
        path_control(poses[:-1], "straight")


def test_global_conflict_search_keeps_distinct_alternatives():
    from course_r19_optimization import optimize
    f, s, q = data(3)
    f["0"]["interval"] = [0, 75]
    f["1"]["interval"] = [0, 60]
    f["2"]["interval"] = [0, 90]
    with pytest.raises(ValueError):
        select(f, s, q, set(), set(), {"0"}, 2)
    assert set(optimize(f, s, q, set(), set(), {"0"}, 2)) == {"1", "2"}
    with pytest.raises(ValueError):
        optimize(f, s, q, set(), set(), set(), 3)
    q["1"]["question"] = q["2"]["question"].lower()
    with pytest.raises(ValueError):
        optimize(f, s, q, set(), set(), set(), 2)


def test_census_coverage():
    from course_r19_supply import census_blockers
    f, s, q = data(3)
    f["2"]["task"] = "T4"
    with pytest.raises(ValueError):
        census_blockers(f, s, q, {}, {}, {})
    paths = {"2": dict(votes={"eight1": "test", "eight2": "test"}, stable=False, eligible=False)}
    blocked, support = census_blockers(f, s, q, {"0": "gap"}, {"0": "test", "1": "uncertain"}, paths)
    assert len(blocked) == 3 and not support


def test_rounded_distance_and_full_scope_hold():
    from course_r19_release import validate_numeric, precision_holds
    f, s, q = data(2)
    for k in f:
        f[k].update(task="T1", distance={"stable": True})
        q[k].update(task="T1", answer="0.01", metadata={"value": 0.0099})
    validate_numeric(q.values())
    for string in ["0.00", "-0.0", "NaN", "-1", "Infinity", "n/a"]:
        q["1"].update(answer=string, metadata={"value": 0.001})
        assert precision_holds(f, s, q, set(), set()) == {connected(f["0"])}
        with pytest.raises(ValueError):
            validate_numeric(q.values())
