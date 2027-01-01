"""CPU geometry variants used in the r18 development comparison."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, label
from spatial_pipeline.qa.geometry import (
    RejectedCandidate,
    camera_coordinates,
    motion_direction,
)

CROPS = ((0, 210), (225, 435))
SHORT_FRAMES = tuple(range(0, 211, 30))
D1_SPECS = {
    "primary": (2, 1.5),
    "erode_1": (1, 1.5),
    "erode_3": (3, 1.5),
    "tukey_1": (2, 1.0),
    "tukey_2": (2, 2.0),
}
MOTION_THRESHOLDS = {
    "distance_1.0": {"min_motion_displacement_m": 1.0},
    "distance_1.2": {"min_motion_displacement_m": 1.2},
    "distance_1.5": {"min_motion_displacement_m": 1.5},
    "distance_2.0": {"min_motion_displacement_m": 2.0},
    "coherence_0.75": {"min_motion_coherence": 0.75},
    "coherence_0.85": {"min_motion_coherence": 0.85},
    "coherence_0.90": {"min_motion_coherence": 0.90},
    "margin_15": {"motion_margin_deg": 15.0},
    "margin_20": {"motion_margin_deg": 20.0},
    "combined_1": {
        "min_motion_displacement_m": 1.0, "min_motion_coherence": 0.75,
        "motion_margin_deg": 15.0,
    },
    "combined_2": {
        "min_motion_displacement_m": 1.2, "min_motion_coherence": 0.85,
        "motion_margin_deg": 20.0,
    },
}


def backproject(depth, inverse_intrinsics, rows, columns):
    """Lift integer pixel centers and z-depth to camera coordinates."""
    grid = np.column_stack((columns, rows, np.ones(len(rows))))
    rays = grid @ inverse_intrinsics.T
    return rays * (depth[rows, columns] / rays[:, 2])[:, None]


def visible_color_support(mask):
    """Report unfiltered area and contact with the image grid boundary."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected a nonempty binary mask on the video grid")
    edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return int(mask.sum()), bool(edge)


def filter_depth(depth, support, config, fence):
    """Use the teacher count and coverage limits after a depth-tail filter."""
    if depth.ndim != 2 or depth.shape != support.shape or support.dtype != np.bool_:
        raise ValueError("Depth and binary support must share a 2D grid")
    rows, columns = np.nonzero(support)
    candidate = depth[rows, columns]
    valid = np.isfinite(candidate) & (candidate > 0)
    if np.count_nonzero(valid) < config.min_valid_depth_pixels:
        raise RejectedCandidate("insufficient_positive_depth")
    quartile_1, quartile_3 = np.quantile(candidate[valid], (0.25, 0.75))
    spread = quartile_3 - quartile_1
    inliers = valid & (candidate >= quartile_1 - fence * spread) & (
        candidate <= quartile_3 + fence * spread
    )
    count = np.count_nonzero(inliers)
    if count < config.min_valid_depth_pixels or count < len(rows) * config.min_valid_depth_fraction:
        raise RejectedCandidate("insufficient_depth_after_filter")
    return rows[inliers], columns[inliers]


def filtered_points(depth, mask, inverse_intrinsics, config, *, radius, fence):
    """Backproject an eroded mask after removing image-local depth tails."""
    eroded = binary_erosion(mask, iterations=radius)
    rows, columns = filter_depth(depth, eroded, config, fence)
    return backproject(depth, inverse_intrinsics, rows, columns)


def compact_points(depth, mask, inverse_intrinsics, config):
    """Track a central support proxy whose physical rigidity is unverified."""
    components, count = label(mask)
    if not count:
        raise RejectedCandidate("empty_compact_support")
    largest = int(np.bincount(components.ravel())[1:].argmax()) + 1
    interior = components == largest
    radius, fence = D1_SPECS["primary"]
    eroded = binary_erosion(interior, iterations=radius)
    distance = distance_transform_edt(np.pad(interior, 1))[1:-1, 1:-1]
    # Apply the fence to the largest component before selecting its central band.
    rows, columns = filter_depth(depth, eroded, config, fence)
    min_distance = np.quantile(distance[rows, columns], 0.75)
    keep = distance[rows, columns] >= min_distance
    if np.count_nonzero(keep) < config.min_valid_depth_pixels:
        raise RejectedCandidate("insufficient_compact_support")
    return backproject(depth, inverse_intrinsics, rows[keep], columns[keep])


def trimmed_position(points):
    """Trim the bottom and top 10% independently on each camera axis."""
    tail = len(points) // 10
    if not tail:
        return np.mean(points, axis=0)
    core = np.partition(points, (tail, len(points) - tail - 1), axis=0)[tail:-tail]
    return core.mean(axis=0)


def world_position(position_camera, c2w):
    return np.asarray(position_camera) @ c2w[:3, :3].T + c2w[:3, 3]


def motion_result(world, start_pose, config):
    """Keep unavailable observations distinct from a geometric rejection."""
    if any(item is None for item in world):
        return {"status": "unknown", "reason": "insufficient_position_support"}
    try:
        answer, angle, distance, coherence = motion_direction(
            camera_coordinates(world, start_pose), config
        )
    except RejectedCandidate as error:
        return {"status": "rejected", "reason": str(error)}
    return {
        "status": "answered", "answer": answer, "angle_deg": angle,
        "displacement": distance, "coherence": coherence,
    }


def threshold_results(world, start_pose, config):
    """Replay the complete single-factor grid and two frozen combinations."""
    return {
        name: motion_result(world, start_pose, replace(config, **params))
        for name, params in MOTION_THRESHOLDS.items()
    }


def suppress(result, flag):
    if flag is None:
        return {"status": "unknown", "reason": "unavailable_screen"}
    if flag:
        return {"status": "rejected", "reason": "visible_support_change"}
    return result.copy()


def compare_answer(result, original):
    if result["status"] != "answered":
        return result["status"]
    return "same" if result["answer"] == original else "changed"


def find_short_view(task, frames):
    """Classify M0 eligibility under the hypothetical 211-frame sampler."""
    if task == "T4":
        return "retain_30_seconds", None
    first, last = frames[0], frames[-1]
    for index, (start, end) in enumerate(CROPS):
        if start <= first <= last <= end:
            if first - start in SHORT_FRAMES and last - start in SHORT_FRAMES:
                return "exact", index
            return "in_crop_off_grid", index
    if any(start <= last and first <= end for start, end in CROPS):
        return "partly_outside_or_crosses", None
    return "fully_omitted", None


def motion_clusters(items):
    """Group closed-overlap windows by authenticated source and target."""
    indexed = defaultdict(list)
    for item in items:
        indexed[item["slot"], item["target"]].append(item)
    result = []
    for windows in indexed.values():
        end = -1
        for window in sorted(windows, key=lambda item: (item["first"], item["last"], item["id"])):
            if window["first"] > end:
                result.append([])
                end = -1
            result[-1].append(window)
            end = max(end, window["last"])
    return result


def sample_endpoints(frames, count):
    """Model the hypothesized endpoint-inclusive floor-linspace sampler."""
    if count <= 1 or frames < count:
        raise ValueError("Endpoint-inclusive sampling requires at least two samples")
    return tuple(i * (frames - 1) // (count - 1) for i in range(count))
