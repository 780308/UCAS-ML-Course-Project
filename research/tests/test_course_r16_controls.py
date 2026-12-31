"""Outer checks against same-frame review swaps and missing slot denominators."""

from copy import deepcopy

import course_r16_controls as control
import pytest
from course_r16_counts import ARMS
from test_course_r16_blind import fixture, result
from test_course_r16_counts import pos


def test_same_frame_review_swap(tmp_path, monkeypatch):
    study, sources, alias = fixture(tmp_path, monkeypatch)
    second = deepcopy(study[alias])
    second.update(id="different", question="Another query at the same time")
    study["other"] = second
    panel = tmp_path / "input"
    try:
        pins = control.prepare_review(study, sources, "eight", panel)
        responses = result(alias, "eight") + result("other", "eight")
        changed = {alias: second, "other": study[alias]}
        with pytest.raises(ValueError, match="assignment"):
            control.seal_review(
                changed, sources, "eight", panel, pins, responses, tmp_path / "wrong"
            )
        assert not (tmp_path / "wrong").exists()
        control.seal_review(
            study, sources, "eight", panel, pins, responses, tmp_path / "valid"
        )
    finally:
        if panel.is_dir():
            panel.chmod(0o700)
            for sub in panel.iterdir():
                if sub.is_dir():
                    sub.chmod(0o700)


def test_never_shorten_registration():
    registered = [pos(i, min(5, i), f"videos/{i}.mp4") for i in range(1, 7)]
    pin = control.registration_pin(registered)
    selected = {arm: [] for arm in ARMS}
    completed = {1: registered[0]["source"]}
    results = control.registered_score(registered, pin, completed, selected, {})
    assert results["registered_positions"] == 6
    assert results["positions_without_source"] == 5
    assert all(
        c["lower_per_registered_position"] is None
        for c in results["contrasts"].values()
    )
    with pytest.raises(ValueError, match="six"):
        control.registered_score(registered[:1], pin, completed, selected, {})
    with pytest.raises(ValueError, match="completed"):
        control.registered_score(registered, pin, {2: completed[1]}, selected, {})
    changed = deepcopy(registered)
    changed[0]["source"] = "videos/z.mp4"
    with pytest.raises(ValueError, match="allocation"):
        control.registered_score(changed, pin, completed, selected, {})
