"""Check worker routing, postconditions and failure propagation without CUDA."""

from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from profile_course_isolated import BatchStop, isolated


def prepare(monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    course = Mock()
    course.file_sha256.return_value = "fixture"
    call = isolated(course, Path("config"), Path("logs"))
    return course, run, call, (None, Path("video.mp4"), Path("clip"), 0, 30, 30)


def test_resume_no_worker(monkeypatch):
    course, run, call, args = prepare(monkeypatch)
    course._completed.return_value = {"video_sha256": "fixture"}
    assert call(*args) is course._process_clip.return_value
    course._process_clip.assert_called_once_with(*args)
    run.assert_not_called()


def test_single_blocking_worker(monkeypatch):
    course, run, call, args = prepare(monkeypatch)
    course._completed.side_effect = [None, {"video_sha256": "fixture"}]
    assert call(*args) == {"video_sha256": "fixture", "resumed": False}
    run.assert_called_once()
    assert run.call_args.args[0][-5:] == ["--worker", "config", "video.mp4", "clip", "logs/clip.jsonl"]
    assert run.call_args.kwargs == {"check": True}
    course._process_clip.assert_not_called()


@pytest.mark.parametrize("case", ["exit", "missing", "wrong", "tail"])
def test_failure_stops_batch(monkeypatch, case):
    course, run, call, args = prepare(monkeypatch)
    course._completed.side_effect = [None, {"video_sha256": "other"} if case == "wrong" else None]
    if case == "exit":
        run.side_effect = subprocess.CalledProcessError(1, [])
    if case == "tail":
        args = args[:-1] + (31,)
    with pytest.raises(BatchStop):
        call(*args)
    assert not issubclass(BatchStop, Exception)
    if case == "tail":
        run.assert_not_called()
