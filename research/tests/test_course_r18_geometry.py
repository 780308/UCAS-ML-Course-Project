from types import SimpleNamespace

import numpy as np
import pytest
from course_r18_geometry import (
    backproject,
    compare_answer,
    filter_depth,
    filtered_points,
    find_short_view,
    motion_clusters,
    motion_result,
    sample_endpoints,
    suppress,
    threshold_results,
    trimmed_position,
    visible_color_support,
    world_position,
)
from course_r18_geometry_run import common_surface_displacement, obtain_shared_scale
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.geometry import RejectedCandidate


def test_tukey_filter_preserves_depth_plateau_and_drops_tail():
    depth = np.full((12, 12), 4.0)
    depth[3, 4] = 0.1
    depth[7, 8] = 50
    mask = np.ones_like(depth, dtype=bool)
    cloud = filtered_points(depth, mask, np.eye(3), QAConfig(), radius=1, fence=1.5)
    assert cloud.shape == (98, 3)
    assert (cloud[:, 2] == 4.0).all()
    assert visible_color_support(mask) == (144, True)


def test_depth_fails_closed_when_remaining_pixels_do_not_support_geometry():
    depth = np.ones((10, 10))
    mask = np.zeros_like(depth, dtype=bool)
    mask[1:9, 1:9] = True
    depth[1, 1] = np.nan
    with pytest.raises(RejectedCandidate):
        filter_depth(depth, mask, QAConfig(), 1.5)
    assert visible_color_support(mask) == (64, False)
    with pytest.raises(ValueError):
        filter_depth(depth[1:], mask, QAConfig(), 1.5)


def test_world_projection_uses_camera_to_world_and_nonunit_ray():
    inverse_intrinsics = np.eye(3)
    inverse_intrinsics[2, 2] = 0.5
    camera = backproject(np.array([[0.0, 2.0]]), inverse_intrinsics, np.array([0]), np.array([1]))
    assert np.allclose(camera, [[4.0, 0.0, 2.0]])
    pose = np.eye(4)
    pose[:3, 3] = [-2, 1, 3]
    assert np.allclose(world_position(camera, pose), [[2.0, 1.0, 5.0]])


def test_trimmed_mean_rejects_coherent_but_unrepresentative_outlier():
    points = np.zeros((10, 3))
    points[0] = [12, 30, -42]
    assert not np.allclose(points.mean(axis=0), np.zeros(3))
    assert np.allclose(trimmed_position(points), np.zeros(3))


def test_threshold_replay_preserves_teacher_boundaries_and_unknowns():
    config = QAConfig()
    world = np.array([[0.0, 0.0, z] for z in [0.0, 0.28, 0.65, 0.95]])
    base = motion_result(world, np.eye(4), config)
    assert base["answer"] == "forward"
    alternatives = threshold_results(world, np.eye(4), config)
    assert len(alternatives) == 11
    assert alternatives["distance_1.0"]["status"] == "rejected"
    assert alternatives["coherence_0.90"]["answer"] == "forward"
    assert alternatives["margin_20"]["answer"] == "forward"
    assert alternatives["combined_1"]["status"] == "rejected"
    for result in threshold_results([None, *world[1:]], np.eye(4), config).values():
        assert compare_answer(result, "forward") == "unknown"
    assert suppress(base, None)["status"] == "unknown"
    assert suppress(base, True)["status"] == "rejected"
    assert suppress(base, False) == base


def test_transitive_closed_window_grouping_keeps_target_and_source_boundaries():
    def row(qa_id, start, end, slot=1, target="a"):
        return {"id": qa_id, "first": start, "last": end, "target": target, "slot": slot}
    groups = motion_clusters([
        row("first", 12, 24), row("touched", 24, 28), row("broader", 16, 27),
        row("disjoint", 29, 45), row("second_track", 14, 28, target="b"),
        row("second_source", 14, 28, slot=2),
    ])
    assert [[item["id"] for item in group] for group in groups] == [
        ["first", "broader", "touched"], ["disjoint"], ["second_track"], ["second_source"],
    ]


def test_short_view_uses_parent_local_indices_and_never_moves_a_query():
    assert sample_endpoints(450, 8) == (0, 64, 128, 192, 256, 320, 384, 449)
    assert sample_endpoints(211, 8) == tuple(range(0, 211, 30))
    assert find_short_view("T3", [60, 75, 90, 105, 120]) == ("exact", 0)
    assert find_short_view("T3", [225, 240, 255, 270, 285]) == ("exact", 1)
    assert find_short_view("T3", [60, 75, 90, 105]) == ("in_crop_off_grid", 0)
    assert find_short_view("T3", [210, 225, 240, 255]) == ("partly_outside_or_crosses", None)
    assert find_short_view("T1", [220]) == ("fully_omitted", None)
    assert find_short_view("T4", [0, 435]) == ("retain_30_seconds", None)


def test_repeated_image_features_compare_contiguous_arrays(tmp_path):
    path = tmp_path / "depth.npy"
    np.save(path, np.ones((32, 32)))
    mask = np.ones((32, 32), dtype=bool)
    camera = np.eye(4)
    original = SimpleNamespace(depth=path, inverse_intrinsics=np.eye(3), c2w=camera)
    moved = camera.copy()
    moved[0, 3] = 2
    later = SimpleNamespace(depth=path, inverse_intrinsics=np.eye(3), c2w=moved)
    points = [(3, 3), (5, 8), (18, 14), (24, 21), (25, 5)]
    stats = common_surface_displacement(list(zip(points, points)), original, later, mask, mask)
    assert stats["status"] == "measured"
    assert stats["points"] == len(points)
    assert stats["median_shift"] == [2.0, 0.0, 0.0]


def test_shared_scale_requires_native_intrinsics_and_runs_teacher_if_present(tmp_path):
    archive = {}
    metadata = {"geometry": {"fuser_method": "direct"}, "frames": []}
    local_frames = {}
    (tmp_path / "pose").mkdir()
    for frame in (0, 15):
        path = f"pose/frame_{frame:06d}_reference_depth.npy"
        np.save(tmp_path / path, np.full((32, 32), 4.0))
        archive[path] = "fixture"
        depth = tmp_path / f"depth-{frame}.npy"
        np.save(depth, np.full((32, 32), 2.0))
        pose = np.eye(4)
        pose[0, 3] = 2 + frame
        local_frames[frame] = SimpleNamespace(depth=depth)
        metadata["frames"].append({
            "frame_id": frame, "intrinsics": np.eye(3).tolist(), "T_world_from_camera": pose.tolist(),
        })
    clip = SimpleNamespace(frames=local_frames, metadata=tmp_path / "metadata.json")
    missing, estimate = obtain_shared_scale(clip, metadata, archive)
    assert missing["reason"] == "native_da3_intrinsics_missing"
    assert missing["reference_depth_frames"] == 2
    assert not estimate
    metadata["geometry"]["reference_intrinsics_source"] = "da3_nested/native_rgb"
    for row in metadata["frames"]:
        row["reference_intrinsics"] = np.eye(3).tolist()
    status, estimate = obtain_shared_scale(clip, metadata, archive)
    assert status["status"] == "compatible"
    assert estimate[15][0, 3] == pytest.approx(8.5)
