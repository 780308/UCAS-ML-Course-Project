"""Differential checks and separately constructed manipulation tests."""

from random import Random

import pytest

from course_r17_capacity import TASKS, _priority, compare


def population(n):
    rng = Random(n)
    result = []
    for i in range(n):
        clip = rng.choice(("alpha", "bravo", "charlie"))
        task = rng.choice(TASKS)
        g = rng.choice(("pass", "risk", "unknown", "outside"))
        u = rng.randint(1, 6)
        result.append(
            dict(
                id=str(i),
                clip=clip,
                task=task,
                grade=g,
                timed=(g != "outside"),
                unit=f"{clip}/{task}/u{u}",
                group=f"{clip}/{task}/g{u % 3}",
            )
        )
    return result


@pytest.mark.parametrize("n", [0, 1, 17, 200, 1301])
def test_replay(n):
    rows = population(n)
    counts, ids = compare(rows)
    assert (counts, ids) == compare(list(reversed(rows)))
    assert ids["raw"]["S0"] == sorted(r["id"] for r in rows)
    used = counts["by_task"]["all"]["strata"]["quota_total"]
    assert all(len(v) == used for v in ids["matched"].values())
    for task in TASKS:
        draws = counts["by_task"][task]
        assert draws["raw"]["strategies"]["S1"]["n"] == sum(
            r["task"] == task and r["timed"] for r in rows
        )
        assert draws["capped"]["strategies"]["S2"]["n"] == len(
            {r["unit"] for r in rows if r["task"] == task and r["grade"] == "pass"}
        )
    try:
        from course_r12_policy import compare as original
    except ModuleNotFoundError as error:
        if error.name != "course_r12_policy":
            raise
    else:
        assert original(rows) == (counts, ids)


def test_alternative_representatives_and_empty_strata():
    keys = sorted(["0", "1", "2"], key=_priority)
    items = [
        dict(
            id=i,
            clip="c",
            task="T2",
            group="a",
            unit="u",
            grade=grade,
            timed=grade != "outside",
        )
        for i, grade in zip(keys, ("outside", "risk", "pass"), strict=True)
    ]
    summary, result = compare(items)
    for j, arm in enumerate(("S0", "S1", "S2")):
        assert result["matched"][arm] == [keys[j]]
    counts = summary["by_task"]["all"]
    assert counts["matched"]["union"] == 3 and counts["matched"]["triple"] == 0
    assert counts["strata"]["empty"] == 3
    assert counts["strata"]["forced_all"] == 1


@pytest.mark.parametrize("error", ["id", "cross", "timing", "leak"])
def test_inconsistent_inputs(error):
    rows = population(10)
    change = dict(id=rows[0]["id"])
    if error == "cross":
        change = {"clip": "other", "unit": rows[0]["unit"]}
    if error == "timing":
        change = {"grade": "unknown", "timed": False}
    if error == "leak":
        change = {"answer": "opaque"}
    rows[1].update(change)
    with pytest.raises(ValueError):
        compare(rows)
