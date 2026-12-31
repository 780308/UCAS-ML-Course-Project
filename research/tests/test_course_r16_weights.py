"""The early checkpoint check must never authorize an incomplete download."""

import json

import pytest
from course_r16_weights import parse_header


@pytest.mark.parametrize(
    "error",
    [
        "correct",
        "incomplete",
        "offset",
        "dtype",
        "wrong_index",
        "wrong_size",
        "header",
        "length",
    ],
)
def test_weight_layout(tmp_path, error):
    header = {"layer": {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}}
    if error == "offset":
        header["layer"]["data_offsets"] = [2, 18]
    if error == "dtype":
        header["layer"]["dtype"] = "F16"
    if error == "wrong_size":
        header["layer"]["shape"] = [2, 3]
    raw = json.dumps(header).encode()
    path = tmp_path / "partial"
    path.write_bytes(
        (len(raw) + (50 if error == "header" else 0)).to_bytes(8, "little")
        + raw
        + b"x" * 4
    )
    expected = len(raw) + 8 + 16 + (2 if error == "length" else 0)
    tensors = {"other" if error == "wrong_index" else "layer"}
    if error == "correct":
        assert parse_header(path, expected, tensors, True) == {"layer": (2, 4)}
        path.write_bytes(path.read_bytes() + b"x" * 12)
        assert parse_header(path, expected, tensors) == {"layer": (2, 4)}
    else:
        with pytest.raises(ValueError):
            parse_header(path, expected, tensors, error != "incomplete")
