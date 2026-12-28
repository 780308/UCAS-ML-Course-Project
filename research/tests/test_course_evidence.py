"""Synthetic timing and grouping tests. No media or instructor answers."""

from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_evidence import INDICES, in_window, review_plan


def row(name, times, task="T3", objects=("target",), video="video"):
    return dict(id=name, task=task, video_path=video,
                metadata=dict(timestamps_s=times, object_ids=objects))


def test_grid():
    assert INDICES == (0, 64, 128, 192, 256, 320, 384, 449)
    assert in_window(0, 0) == [0]
    assert in_window(25.6, 449 / 15) == [384, 449]
    counts = Counter(len(in_window(i, i + length))
                     for length in range(3, 9) for i in range(30 - length))
    assert counts == {0: 9, 1: 88, 2: 50}


def test_transitive_and_ties():
    rows = [row("a", range(4)), row("b", range(3, 8)), row("c", range(7, 14)),
            row("d", range(14, 18)), row("e", range(7, 14), video="other")]
    plan = review_plan(rows)
    assert plan == review_plan(reversed(rows))
    assert [g["representative"] for g in plan] == ["e", "c", "d"]
    assert [g["inspect"] for g in plan] == [True, True, False]
    assert len(plan[1]["members"]) == 3


def test_static_roles_and_audit_cap():
    rows = [row(str(i), [0], "T2", ("x", "y", str(i))) for i in range(5)]
    rows.extend([row("z", [1], "T2", ("0", "x", "y")),
                 row("p", [4], "T1", ("y", "x")), row("q", [5], "T1", ("x", "y")),
                 row("r", [2], "T1", ("x", "z")), row("s", range(30), "T4", ())])
    plan = review_plan(rows)
    assert len(plan) == 8
    assert sorted(g["representative"] for g in plan if g["inspect"]) == ["0", "1", "2", "p", "s"]
    assert sum(g["time_pass"] for g in plan) == 7


def test_reject_invalid():
    with pytest.raises(ValueError, match="Duplicate"):
        review_plan([row("x", range(5))] * 2)
    with pytest.raises(ValueError, match="timestamps"):
        review_plan([row("x", [1, 2, 3, float("nan")])])
    with pytest.raises(ValueError, match="object tuple"):
        review_plan([row("x", [2], "T1", ("a", "a"))])
