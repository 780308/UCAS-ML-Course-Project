from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from course_r19_generation import (
    CONFIG,
    Support,
    classify_motion,
    cohort_key,
    color_word,
    make_record,
    motion_windows,
    observation_names,
    row_key,
    select_cached,
    views,
)
from course_r19_generation_media import build_media, crop_stream
from spatial_pipeline.qa.geometry import RejectedCandidate
from spatial_pipeline.qa.source import Track


def test_new_semantics_are_parent_based_and_direction_roles_remain_ordered():
    assert cohort_key("p", "T1", ("b", "a"), (225,)) == cohort_key("p", "T1", ("a", "b"), (225,))
    assert cohort_key("p", "T2", ("b", "a", "c"), (225,)) != cohort_key("p", "T2", ("a", "b", "c"), (225,))
    assert cohort_key("p", "T3", ("a",), (225, 240, 255, 270, 285)) == cohort_key("p", "T3", ("a",), (225, 285))


def test_exact_motion_windows_require_native_interior_and_are_retimed():
    base, first, later = views("videos/parent.mp4", ["b5-a.mp4", "b5-b.mp4"])
    native = set(range(0, 450, 15))
    assert list(motion_windows(base, native)) == []
    assert list(motion_windows(first, native))[0] == (0, 15, 30, 45, 60)
    assert (225, 240, 255, 270, 285) in list(motion_windows(later, native))
    assert (225, 240, 255, 270, 285) not in list(motion_windows(later, native - {255}))
    clip = SimpleNamespace(
        video_digest="parent",
        frames={i: SimpleNamespace(timestamp=i / 15) for i in native},
    )
    row = make_record(
        clip, later, "T3", ("car",), (225, 240, 255, 270, 285),
        [("green sedan", "exact_color")], "left", {},
    )
    assert row["video_path"] == "b5-b.mp4"
    assert row["metadata"]["frame_ids"] == [0, 15, 30, 45, 60]
    assert row["metadata"]["timestamps_s"] == [0, 1, 2, 3, 4]
    assert row["metadata"]["sampled_exact_parent_frames"] == [225, 255, 285]
    assert row["question"].startswith("From 0.00 to 4.00 seconds")
    assert row_key(row) == ("videos/parent.mp4", "T3", ("car",), (225, 285))
    with pytest.raises(ValueError, match="exact sampled endpoints"):
        make_record(
            clip, later, "T3", ("car",), (240, 255, 270, 285),
            [("green sedan", "exact_color")], "left", {},
        )


def test_only_observed_distinct_color_can_resolve_same_category_rivals():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[2:30, 2:15, 0] = 255
    image[2:30, 17:30, 2] = 255
    mask = image[..., 0] == 255
    assert color_word(image, mask) == "red"
    blue = color_word(image, image[..., 2] == 255)
    assert blue == "blue"
    a = Track("a", "sedan", "", [], "", False)
    b = Track("b", "sedan", "", [], "", False)
    tracked = {"a": "sedan", "b": "sedan"}
    assert observation_names([a], tracked, {"a": "red"}) == {}
    assert observation_names([a, b], tracked, {"a": "red", "b": blue}) == {
        "a": ("red sedan", "exact_mask_color_with_recorded_rivals"),
        "b": ("blue sedan", "exact_mask_color_with_recorded_rivals"),
    }
    assert observation_names([a, b], tracked, {"a": "red", "b": "red"}) == {}


def test_motion_uses_every_observation_and_initial_orientation():
    camera = np.eye(4)
    camera[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    frames = [SimpleNamespace(c2w=camera.copy()) for _ in range(5)]
    for index, frame in enumerate(frames[1:], 1):
        frame.c2w[:3, :3] = np.eye(3)
        frame.c2w[0, 3] = index / 2
    points = [np.array([0, 0, 4])] + [np.array([4, 0, 0]) for _ in range(1, 5)]
    support = [Support(1, False, point, point, point, None, None, None) for point in points]
    answer, measurement = classify_motion(frames, support, CONFIG)
    assert answer == "forward"
    assert measurement["horizontal_displacement_m"] == 2.0
    support[2].plain = support[2].trimmed = support[2].clean = np.array([-10, 0, 0])
    with pytest.raises(RejectedCandidate, match="inconsistent_object_motion"):
        classify_motion(frames, support, CONFIG)


def test_cached_selection_keeps_unchanged_best_timed_parent_per_proxy_unit():
    def row(identifier, first, last):
        return {
            "id": identifier, "task": "T3", "answer": "forward", "video_path": "videos/one.mp4",
            "metadata": {"frame_ids": list(range(first, last + 1, 15)), "object_ids": ["car"],
                         "angle_deg": 0},
        }

    def geometry(label):
        return {"T3": {
            "area_ratio": 0.95, "border_contact_change": False,
            "results": {name: {"answer": label}
                        for name in ("coordinate_median", "trimmed_mean", "trimmed_D1", "compact")},
        }}

    weak = row("one", 0, 75)
    strong = row("two", 0, 90)
    outside = row("three", 15, 60)
    diagnostics = {"one": geometry("left"), "two": geometry("forward"), "three": geometry("forward")}
    assert select_cached([weak, strong, outside], diagnostics) == [strong]


def test_both_derivatives_are_lossless_real_frame_sequences(tmp_path):
    from contextlib import ExitStack
    from fractions import Fraction

    parent = tmp_path / "fixture.mp4"
    with ExitStack() as stack:
        media, stream = crop_stream(stack, parent, (32, 24))
        for index in range(450):
            pixels = np.full((24, 32, 3), index % 251, dtype=np.uint8)
            pixels[3:9, 12:20, 1] = (index * 3) % 251
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 15)
            media.mux(stream.encode(frame))
        media.mux(stream.encode())
    paths, rgb, sheets, checks = build_media(parent, tmp_path, required_shape=(32, 24))
    assert [item["decoded_frames"] for item in checks] == [211, 211]
    assert checks[0]["ordered_rgb_sha256"] != checks[1]["ordered_rgb_sha256"]
    assert rgb[225][0, 0, 0] == 225
    assert len(paths) == 2 and all(path.is_file() for path in paths)
    assert all(len(files) == 2 and all(Path(path).is_file() for path in files) for files in sheets.values())
