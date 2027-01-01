"""Alternative direct checks for separately audited M0 delivery candidates."""

from itertools import combinations
import numpy as np
from scipy.ndimage import binary_erosion

from course_r16_counts import evidence
from course_r18_geometry import trimmed_position
from course_r18_quality import distance_probe
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.geometry import (
    RejectedCandidate, camera_coordinates, motion_direction, relative_direction, surface_points,
)
from spatial_pipeline.qa.source import load_mask

CFG = QAConfig()


def bracket(row, status, observed):
    inside, ends, _ = evidence(row)[2]
    if len(inside) != 1 or None in ends:
        return False
    left, right = ends[0] // 3 * 3, (ends[-1] + 2) // 3 * 3
    frames = row["metadata"]["frame_ids"]
    start, end = frames[0], frames[-1]
    missing = set(range(left, min(447, right)+1, 3)) - set(observed)
    if status == "boundary":
        return right == 450 and not missing
    return bool(status == "interrupted" and right <= 447 and missing
                and all(i < start or i > end for i in missing))


def directions(masks, depth, inverse, answer):
    occupied = np.stack(masks).sum(0)
    cores = [mask & (occupied == 1) for mask in masks]
    if any(not mask.any() or core.sum()*100 < 95*mask.sum()
           for mask, core in zip(masks, cores)):
        return False
    for group in (masks, cores, [binary_erosion(m, structure=np.ones((3, 3))) for m in cores]):
        clouds = [surface_points(depth, mask, inverse, CFG) for mask in group]
        for estimator in (np.mean, np.median):
            if relative_direction([estimator(p, axis=0) for p in clouds], CFG)[0] != answer:
                return False
    return True


def check_item(clip, row, status, observed):
    dates, obj = (row["metadata"][k] for k in ("frame_ids", "object_ids"))
    if row["task"] == "T3":
        if not bracket(row, status, observed) or dates != list(range(dates[0], dates[-1]+1, 15)):
            return False
    estimators = [[], [], []]
    try:
        for i in dates:
            frame = clip.frames[i]
            seen = {t.object_id: ob for t, ob in clip.visible[i]}
            masks = [load_mask(seen[o].mask) for o in obj]
            depth = np.load(frame.depth, mmap_mode="r", allow_pickle=False)
            inv = frame.inverse_intrinsics
            if row["task"] == "T1":
                return (not np.any(masks[0] & masks[1])
                        and distance_probe(depth, masks, inv)["stable"])
            if row["task"] == "T2":
                return directions(masks, depth, inv, row["answer"])
            xyz = surface_points(depth, masks[0], inv, CFG)
            for world, point in zip(estimators, [np.mean(xyz, axis=0), np.median(xyz, axis=0),
                                                 trimmed_position(xyz)]):
                world.append(frame.c2w[:3, :3] @ point + frame.c2w[:3, 3])
        return all(motion_direction(camera_coordinates(x, clip.frames[dates[0]].c2w), CFG)[0]
                   == row["answer"] for x in estimators)
    except RejectedCandidate:
        return False
