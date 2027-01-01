"""Reproduce the trajectory check independently of the visual ballot."""

import numpy as np
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.geometry import camera_coordinates, ego_motion, RejectedCandidate


def progressive(axes):
    points = np.asarray(axes, dtype=float)
    if points.shape != (30, 2) or not np.isfinite(points).all():
        raise ValueError("Require 30 complete horizontal positions")
    delta = np.diff(points, axis=0)
    net = points[-1] - points[0]
    return bool(np.linalg.norm(net) >= 0.9 * np.linalg.norm(delta, axis=1).sum()
                and (delta @ net > 0).all())


def path_control(poses, label):
    poses = np.asarray(poses, dtype=float)
    if poses.shape != (30, 4, 4) or not np.isfinite(poses).all():
        raise ValueError("Require a complete pose series")
    world = poses[:, :3, 3]
    for first, end in ((0, 30), (1, 30), (0, 29), (1, 29)):
        try:
            result, _, _ = ego_motion(camera_coordinates(world[first:end], poses[first]), QAConfig())
        except RejectedCandidate:
            return False
        if result != label:
            return False
    return label != "straight" or progressive(camera_coordinates(world, poses[0])[:, [0, 2]])
