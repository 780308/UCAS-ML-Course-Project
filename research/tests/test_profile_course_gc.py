"""Exercise the optional profiling guard on CPU using simulated byte counts."""

import io
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from profile_course_gc import ResourceStop, guarded


class FakeOOM(RuntimeError):
    pass


def fixture():
    cuda = Mock()
    cuda.OutOfMemoryError = FakeOOM
    cuda.is_initialized.return_value = True
    cuda.mem_get_info.return_value = (22 * 2**30, 24 * 2**30)
    cuda.memory_allocated.return_value = 0
    cuda.memory_reserved.return_value = 0
    return cuda, io.StringIO(), Mock(return_value={"resumed": False})


def test_guard_preserves_results_and_skips_resume():
    cuda, stream, process = fixture()
    call = guarded(process, cuda, stream)
    args = (None, "source", Path("clip"), 0, 30, 30)
    assert call(*args) is process.return_value
    process.assert_called_once_with(*args)
    assert json.loads(stream.getvalue())["after"]["allocated"] == 0
    process.return_value = {"resumed": True}
    assert call(*args)["resumed"]
    cuda.empty_cache.assert_called_once_with()
    assert len(stream.getvalue().splitlines()) == 1


@pytest.mark.parametrize("case", ["live", "free", "oom", "wrapped", "telemetry"])
def test_guard_stops_before_next_input(case):
    cuda, stream, process = fixture()
    if case == "live":
        cuda.memory_allocated.return_value = 2**30 + 1
    elif case == "free":
        cuda.mem_get_info.return_value = (21 * 2**30 - 1, 24 * 2**30)
    elif case == "oom":
        process.side_effect = FakeOOM()
    elif case == "wrapped":
        process.side_effect = RuntimeError("Wrapped stage failure")
    else:
        cuda.synchronize.side_effect = RuntimeError()
    with pytest.raises(ResourceStop):
        guarded(process, cuda, stream)(None, None, Path("clip"))
    assert not issubclass(ResourceStop, Exception)
