"""Compare course object motion in two translation frames with a shared orientation."""

import numpy as np

from spatial_pipeline.qa import geometry
from spatial_pipeline.qa.config import QAConfig


def _path_metrics(xyz, config):
    delta = xyz[-1] - xyz[0]
    path = xyz[:, [0, 2]]
    traveled = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    rejection = None
    try:
        direction, angle, distance, coherence = geometry.motion_direction(xyz, config)
    except geometry.RejectedCandidate as error:
        direction = None
        rejection = str(error)
        horizontal_delta = delta[[0, 2]]
        distance = float(np.linalg.norm(horizontal_delta))
        angle = geometry.signed_angle((0, 1), horizontal_delta) if distance else None
        coherence = distance / traveled if traveled else None

    return {
        "xyz": xyz.tolist(),
        "delta": delta.tolist(),
        "angle_deg": angle,
        "distance": distance,
        "traveled": traveled,
        "coherence": coherence,
        "direction": direction,
        "rejection": rejection,
    }


def compare_paths(world, c2w, config: QAConfig) -> dict:
    """Compare ordered world points against fixed and per-sample camera origins.

    Both paths express their axes in the first camera orientation.
    The course motion classifier measures distance and travel in the XZ plane.
    """
    if not isinstance(config, QAConfig):
        raise TypeError("config must be a QAConfig")

    points = np.asarray(world)
    poses = np.asarray(c2w)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("world must have shape (N, 3) with N >= 2")
    if poses.shape != (len(points), 4, 4):
        raise ValueError("c2w must have shape (N, 4, 4) with one pose per world point")
    if np.iscomplexobj(points) or np.iscomplexobj(poses):
        raise ValueError("world and c2w must contain real values")

    try:
        with np.errstate(over="raise", invalid="raise"):
            points = points.astype(float, copy=False)
            poses = poses.astype(float, copy=False)
            if not np.isfinite(points).all() or not np.isfinite(poses).all():
                raise ValueError("world and c2w must contain finite values")
            fixed = geometry.camera_coordinates(points, poses[0])
            relative = (points - poses[:, :3, 3]) @ poses[0, :3, :3]
            return {"fixed": _path_metrics(fixed, config), "relative": _path_metrics(relative, config)}
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("world and c2w exceed the numeric range of motion geometry") from error


def swap_depth(label: str | None) -> str | None:
    """Reverse the two depth directions and preserve all other labels."""
    return {"forward": "backward", "backward": "forward"}.get(label, label)
