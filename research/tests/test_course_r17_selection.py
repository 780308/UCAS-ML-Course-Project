"""Coverage for issuance, tamper rejection, missing cells and matched contrasts."""

from copy import deepcopy
from hashlib import sha256

import pytest

from course_r16_controls import registration_pin
from course_r17_production import checked_replay
from course_r17_selection import (
    method_queue,
    paired_selection,
    reopen_production,
    review_production,
    strategies,
)
from test_course_r17_production import (
    registry,
    row,
    screen,
    synthetic_cache,
    worker_position,
)


def source(n):
    return sha256(str(n).encode()).hexdigest()


POSITIONS = [
    dict(slot=i, block=min(i, 5), source=f"videos/{source(i)}.mp4") for i in range(1, 7)
]


def test_external_ledger_authenticates_complete_replay_and_choices(tmp_path):
    live = tmp_path / "live"
    tree = synthetic_cache(live, tracks=True, pixel=32)
    active = worker_position(1, live, tree, tmp_path / "stock")
    book = registry(tree["video.mp4"])
    positions = [active] + [dict(slot=n, status="excluded") for n in range(2, 6)]
    replay = checked_replay(book, positions)
    assert replay["slots"][0]["status"] == "completed"
    inputs = dict(
        schedule=source(11),
        batch=source(12),
        code=source(13),
        sources=[
            dict(
                slot=1,
                outer=source(14),
                tree=source(15),
                manifest=source(16),
                selected=source(17),
                stock_selected_sha256=active["stock_selected_sha256"],
            )
        ]
        + [dict(slot=n, excluded=True) for n in range(2, 6)],
    )
    screening = dict(
        rows=[screen(r, group=str(n)) for n, r in enumerate(replay["candidates"])]
    )
    batch, pin = review_production(book, inputs, replay, screening)
    assert reopen_production(batch, pin, inputs) == batch
    alterations = [
        lambda x: x["production"]["raw"].reverse(),
        lambda x: x["production"]["candidates"][0].update(answer="forged"),
        lambda x: x["production"]["slots"][0]["stock"].pop("selected_sha256"),
        lambda x: x["screening"]["rows"][0].update(grade="risk"),
        lambda x: x["screening"]["rows"][0].update(group="wrong"),
        lambda x: x["production"]["duplicates"].append({"invalid": True}),
        lambda x: x["plan"]["audit"]["rounds"].reverse(),
    ]
    for mutate in alterations:
        other = deepcopy(batch)
        mutate(other)
        with pytest.raises(ValueError, match="data changed"):
            reopen_production(other, pin, inputs)
    with pytest.raises(ValueError, match="Upstream receipt changed"):
        reopen_production(batch, pin, inputs | dict(batch=source(28)))
    altered = deepcopy(replay)
    altered["slots"][0]["stock"].pop("selected_sha256")
    with pytest.raises(ValueError, match="Changed worker samples"):
        review_production(book, inputs, altered, screening)
    with pytest.raises(ValueError, match="partial"):
        invalid = deepcopy(replay)
        invalid["slots"][1]["status"] = "unstarted"
        review_production(book, inputs, invalid, screening)


def test_strata_unavailable_zero_and_equivalent_lists():
    item = row("Q01", task="T2") | {"video_path": POSITIONS[0]["source"]}
    completed = {p["slot"]: p["source"] for p in POSITIONS[:-1]}
    plan = strategies(
        POSITIONS,
        registration_pin(POSITIONS),
        completed,
        [item],
        [screen(item)],
        raw=[item],
    )
    assert len(plan["grid"]) == 24
    assert plan["summary"]["by_task"]["all"]["registered_strata"] == dict(
        total=24,
        unavailable=4,
        true_zero=19,
        sampled_out=0,
        observed_no_match=0,
        matched=1,
    )
    output = paired_selection(plan, [item], {"Q01": "K"})
    assert all(m["status"] == "capacity_only" for m in output["decisions"].values())
    assert output["overall"]["bounds"]["S2-S1"]["lower"] == 0
    with pytest.raises(ValueError, match="Mismatched"):
        strategies(
            POSITIONS,
            registration_pin(POSITIONS),
            completed,
            [item],
            [screen(item) | {"unit": "bad"}],
            raw=[item],
        )
    with pytest.raises(ValueError, match="Unknown or substituted"):
        strategies(
            POSITIONS,
            registration_pin(POSITIONS),
            {1: POSITIONS[1]["source"]},
            [],
            [],
            raw=[],
        )


def test_paired_differences_and_blind_union_priority():
    completed = {p["slot"]: p["source"] for p in POSITIONS}
    good = []
    other = []
    rows = []
    from course_r17_capacity import _priority

    for p in POSITIONS[:2]:
        keys = sorted([f"X{p['slot']}", f"Y{p['slot']}"], key=_priority)
        good.append(keys[1])
        other.append(keys[0])
        rows.extend(
            row(k, task="T2", frames=[15 if i == 0 else 0])
            | dict(video_path=p["source"])
            for i, k in enumerate(keys)
        )
    plan = strategies(
        POSITIONS,
        registration_pin(POSITIONS),
        completed,
        rows,
        [screen(r, group=str(i)) for i, r in enumerate(rows)],
        raw=rows,
    )
    ratings = {i: "K" if i in good else "X" for i in good + other}
    ret = paired_selection(plan, rows, ratings)
    assert ret["decisions"]["S1-S0"]["status"] == "signal"
    assert ret["decisions"]["S2-S1"]["status"] == "capacity_only"
    ratings[good[0]] = "P"
    assert (
        paired_selection(plan, rows, ratings)["decisions"]["S1-S0"]["status"]
        == "incomplete"
    )
    new = row("Z", task="T2") | dict(video_path=POSITIONS[0]["source"])
    spare = row("ZZ", task="T2") | dict(video_path=POSITIONS[1]["source"])
    arm = rows + [spare]
    sources = {p["source"]: dict(sha256=source(p["slot"])) for p in POSITIONS[:2]}
    queue = method_queue(
        dict(M0=arm, M1=arm + [new], M2=arm),
        sources,
        b"1234" * 8,
        plan["members"]["matched"],
    )
    assert [item["priority"] for item in queue[:3]] == [0, 1, 1]
    assert queue[0]["id"] == "Z"
    assert len({r["id"] for r in queue}) == len(queue) == 6


def test_sampling_loss_is_not_zero_or_failure():
    source1 = POSITIONS[0]["source"]
    lost = row("lost", task="T3") | dict(video_path=source1)
    plan = strategies(
        POSITIONS, registration_pin(POSITIONS), {1: source1}, [], [], raw=[lost]
    )
    assert plan["summary"]["by_task"]["all"]["registered_strata"] == dict(
        total=24,
        unavailable=20,
        true_zero=3,
        sampled_out=1,
        observed_no_match=0,
        matched=0,
    )
    cell = plan["grid"][2]
    assert (cell["status"], cell["valid"], cell["selected"]) == ("sampled_out", 1, 0)
