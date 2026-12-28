"""Synthetic trajectory checks for fixed and translating camera origins."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spatial_pipeline" / "src"))

from research.src.course_motion import compare_paths, swap_depth
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.geometry import motion_direction


def test_paths_share_initial_rotation_and_differ_by_camera_translation():
    world = np.array([
        [13, 5, 28],
        [14, 6, 28],
        [15, 7, 28],
        [16, 8, 28],
    ])
    poses = np.repeat(np.eye(4)[None], len(world), axis=0)
    poses[0, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    poses[2, :3, :3] = [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
    poses[3, :3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    poses[:, :3, 3] = [[10, 2, 30], [12, 3, 30], [14, 4, 30], [16, 5, 30]]
    original_world = world.copy()
    original_poses = poses.copy()
    config = QAConfig()

    result = compare_paths(world, poses, config)
    fixed, relative = result["fixed"], result["relative"]

    assert fixed["xyz"] == [[2, 3, 3], [2, 4, 4], [2, 5, 5], [2, 6, 6]]
    assert relative["xyz"] == [[2, 3, 3], [2, 3, 2], [2, 3, 1], [2, 3, 0]]
    assert fixed["delta"] == [0, 3, 3]
    assert relative["delta"] == [0, 0, -3]
    assert fixed["direction"] == "forward"
    assert fixed["angle_deg"] == 0
    assert relative["direction"] == "backward"
    assert abs(relative["angle_deg"]) == 180
    for path in (fixed, relative):
        assert (path["direction"], path["angle_deg"], path["distance"], path["coherence"]) == (
            motion_direction(path["xyz"], config)
        )
        assert path["distance"] == path["traveled"] == 3
        assert path["coherence"] == 1
        assert path["rejection"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    np.testing.assert_array_equal(world, original_world)
    np.testing.assert_array_equal(poses, original_poses)


def test_each_path_can_pass_or_fail_independently():
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[1, :3, 3] = [0, 0, 2]
    moving = compare_paths([[1, 2, 4], [1, 2, 6]], poses, QAConfig())
    stationary = compare_paths([[1, 2, 4], [1, 2, 4]], poses, QAConfig())

    assert moving["fixed"]["direction"] == "forward"
    assert moving["relative"]["rejection"] == "insufficient_object_displacement"
    assert stationary["relative"]["direction"] == "backward"
    assert stationary["fixed"]["rejection"] == "insufficient_object_displacement"
    for path in (moving["relative"], stationary["fixed"]):
        assert path["direction"] is None
        assert path["distance"] == path["traveled"] == 0
        assert path["angle_deg"] is path["coherence"] is None


def test_vertical_motion_and_horizontal_loop_keep_defined_metrics():
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    vertical = compare_paths([[0, 0, 0], [0, 1, 0], [0, 2, 0]], poses, QAConfig())
    loop = compare_paths([[0, 0, 0], [1, 1, 0], [0, 2, 0]], poses, QAConfig())

    for path in (*vertical.values(), *loop.values()):
        assert path["rejection"] == "insufficient_object_displacement"
        assert path["direction"] is path["angle_deg"] is None
        assert path["delta"] == [0, 2, 0]
        assert path["distance"] == 0
    assert vertical["fixed"]["traveled"] == 0
    assert vertical["fixed"]["coherence"] is None
    assert loop["fixed"]["traveled"] == 2
    assert loop["fixed"]["coherence"] == 0


@pytest.mark.parametrize(
    ("world", "settings", "direction", "rejection", "angle", "distance", "traveled"),
    [
        ([[0, 0, 0], [0, 0, 0.99]], {"min_motion_displacement_m": 1}, None,
         "insufficient_object_displacement", 0, 0.99, 0.99),
        ([[0, 0, 0], [0, 0, 1]], {"min_motion_displacement_m": 1}, "forward",
         None, 0, 1, 1),
        ([[0, 0, 0], [3.01, 0, 0], [2, 0, 0]], {"min_motion_coherence": 0.5}, None,
         "inconsistent_object_motion", 90, 2, 4.02),
        ([[0, 0, 0], [3, 0, 0], [2, 0, 0]], {"min_motion_coherence": 0.5}, "right",
         None, 90, 2, 4),
        ([[0, 0, 0], [1, 0, np.sqrt(3)]], {"motion_margin_deg": 15}, None,
         "ambiguous_motion_direction", 30, 2, 2),
        ([[0, 0, 0], [1, 0, np.sqrt(3)]], {"motion_margin_deg": 14}, "forward",
         None, 30, 2, 2),
    ],
)
def test_teacher_rejection_boundaries(world, settings, direction, rejection, angle, distance, traveled):
    poses = np.repeat(np.eye(4)[None], len(world), axis=0)
    result = compare_paths(world, poses, QAConfig(**settings))

    assert result["fixed"] == result["relative"]
    path = result["fixed"]
    assert path["direction"] == direction
    assert path["rejection"] == rejection
    assert path["angle_deg"] == pytest.approx(angle)
    assert path["distance"] == pytest.approx(distance)
    assert path["traveled"] == pytest.approx(traveled)
    assert path["coherence"] == pytest.approx(distance / traveled)


@pytest.mark.parametrize("world", [
    [],
    [[0, 0, 0]],
    [[0, 0], [0, 1]],
    [[0, 0, 0], [np.nan, 0, 1]],
    [[0, 0, 0], [0, 0, 1j]],
    [[0, 0, 0], [1e308, 0, 0]],
])
def test_invalid_world_points(world):
    with pytest.raises(ValueError):
        compare_paths(world, [np.eye(4)] * len(world), QAConfig())


@pytest.mark.parametrize("poses", [
    [np.eye(4)],
    [np.eye(3), np.eye(3)],
    [np.eye(4), np.diag([1, 1, 1, np.inf])],
])
def test_invalid_pose_arrays(poses):
    with pytest.raises(ValueError):
        compare_paths([[0, 0, 0], [0, 0, 1]], poses, QAConfig())


def test_invalid_config():
    with pytest.raises(TypeError, match="QAConfig"):
        compare_paths([[0, 0, 0], [0, 0, 1]], [np.eye(4), np.eye(4)], {})


@pytest.mark.parametrize(("label", "expected"), [
    ("forward", "backward"),
    ("backward", "forward"),
    ("left", "left"),
    ("right", "right"),
    (None, None),
])
def test_swap_depth(label, expected):
    assert swap_depth(label) == expected
    assert swap_depth(expected) == label
