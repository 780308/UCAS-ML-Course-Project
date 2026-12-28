"""Synthetic tests for outcome-independent sampling contrasts."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from course_contrasts import contrast_counts, grid_counts, motion_summary


def example(key, times, roles=("a",), task="T3", video="test"):
    return dict(task=task, id=key, video_path=video,
                metadata=dict(object_ids=list(roles), timestamps_s=list(times)))


def test_grid_null_and_equality():
    grid = sum((grid_counts(i) for i in range(4, 9)), grid_counts(3))
    assert grid == {0: 9, 1: 88, 2: 50}
    assert motion_summary([])["at_least_half"] is None
    data = [example("a", range(5)), example("b", range(4, 10))]
    stats = motion_summary(data)
    assert stats["at_least_half"] is True and stats["miss_rate"] == 0.5
    assert stats["overlapping_pairs"] == 1
    assert stats["matched_grid_rate"] == pytest.approx((1 + 20 / 25) / 2)
    assert motion_summary(data + [example("c", range(5), video="other")])["overlapping_pairs"] == 1


def test_timing_and_variant_caps():
    rows = [example("a", range(9)), example("b", range(7)),
            example("c", range(3, 10)), example("d", range(4))]
    result = contrast_counts(rows, {"a": False, "b": False, "c": True})[2]
    assert result["passing_groups"] == 1 and result["variants"] == 2
    assert result["recoverable_groups"] == 1 and result["same_frames_and_roles"] == 1
    assert result["priority_supported_extras"] == 0 and result["frame_supported_extras"] == 1
    assert result["rep_only"] == 0 and result["extra_only"] == 1
    with pytest.raises(ValueError, match="Boolean"):
        contrast_counts(rows, {"a": False})


def test_role_only_and_static_time():
    rows = [example("a", [0], ("x", "y", "z"), "T2"),
            example("b", [0], ("y", "x", "z"), "T2"),
            example("c", [1], ("y", "x", "z"), "T2"),
            example("d", [4], ("x", "y"), "T1"), example("e", [9], ("x", "y"), "T1")]
    static, ordered = contrast_counts(rows)[:2]
    assert ordered["variants"] == ordered["changed_roles"] == ordered["frame_or_role_extras"] == 1
    assert ordered["frame_extras"] == ordered["changed_times"] == 0
    assert static["changed_frames"] == static["changed_times"] == 1
    assert contrast_counts(rows[::-1]) == contrast_counts(rows)


def test_bad_grid_and_empty_cells():
    with pytest.raises(ValueError):
        motion_summary([example("a", [0, 1, 2, 3.1])])
    assert contrast_counts([], {})[3]["variants"] == 0


def test_streaming_input_and_bad_time_order():
    data = [example("rep", range(7)), example("extra", range(6))]
    assert contrast_counts(iter(data)) == contrast_counts(data)
    with pytest.raises(ValueError, match="increasing"):
        motion_summary([example("a", [0, 2, 1, 4])])
