"""Generate exact-frame development questions from authenticated perception."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, permutations

import cv2
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from course_r16_counts import EVAL_FRAMES, canonical, evidence
from course_r18_geometry import (
    CROPS,
    D1_SPECS,
    SHORT_FRAMES,
    filtered_points,
    trimmed_position,
    world_position,
)
from spatial_pipeline.qa.config import QAConfig
from spatial_pipeline.qa.dataset import validate_record
from spatial_pipeline.qa.generate import eligible_references
from spatial_pipeline.qa.geometry import (
    RejectedCandidate,
    camera_coordinates,
    motion_direction,
    relative_direction,
    surface_distance,
    surface_points,
)
from spatial_pipeline.qa.source import load_mask
from spatial_pipeline.qa.templates import QUESTIONS

CONFIG = QAConfig()
MOTION_CONFIG = replace(
    CONFIG, min_motion_displacement_m=1.0, min_motion_coherence=0.75, motion_margin_deg=15.0
)
GEOMETRY_STEP = 15
MIN_MASK_FRACTION = 0.001
SELECTION_SEED = 42
NO_SCALE = "model_estimated_metres_without_independent_scale"
HUE_BINS = (
    ("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 34), ("green", 34, 82),
    ("blue", 82, 127), ("purple", 127, 157), ("red", 157, 180),
)


def priority(identifier):
    return sha256(f"r19-{SELECTION_SEED}|{identifier}".encode()).hexdigest()


def cohort_key(video, task, objects, parent_frames):
    """Compare parent observations across all views, ignoring wording and answer."""
    roles = tuple(sorted(objects)) if task == "T1" else tuple(objects)
    if task == "T3":
        parent_frames = (parent_frames[0], parent_frames[-1])
    return video, task, roles, tuple(parent_frames)


def row_key(row):
    meta = row["metadata"]
    return cohort_key(
        meta.get("parent_video_path", row["video_path"]), row["task"],
        meta["object_ids"], meta.get("parent_frame_ids", meta["frame_ids"]),
    )


@dataclass(frozen=True)
class View:
    name: str
    start: int
    end: int
    anchors: tuple[int, ...]
    media: str

    def local_frame(self, frame):
        if not self.start <= frame <= self.end:
            raise ValueError("Question observation lies outside the view")
        return frame - self.start


def views(original, derivatives):
    return (
        View("fixed_30s", 0, 449, EVAL_FRAMES, original),
        *(
            View(f"b5_{index + 1}", start, end,
                 tuple(start + value for value in SHORT_FRAMES), derivatives[index])
            for index, (start, end) in enumerate(CROPS)
        ),
    )


def motion_windows(view, available):
    """Enumerate exact endpoints only and require every native interior frame."""
    exact = [frame for frame in view.anchors if frame in available]
    for first, last in combinations(exact, 2):
        if not 3 * GEOMETRY_STEP <= last - first <= 8 * GEOMETRY_STEP:
            continue
        frames = tuple(range(first, last + 1, GEOMETRY_STEP))
        if frames[-1] == last and all(frame in available for frame in frames):
            yield frames


def color_word(rgb, mask):
    """Find a dominant broad color inside the eroded exact-frame silhouette."""
    core = binary_erosion(mask, iterations=2)
    if np.count_nonzero(core) < 64:
        return None
    pixels = np.ascontiguousarray(rgb[core][None, :, :])
    h, s, v = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)[0].T
    chromatic = (s >= 88) & (v >= 75)
    counts = Counter()
    for color, lower, upper in HUE_BINS:
        counts[color] += int(np.count_nonzero(chromatic & (h >= lower) & (h < upper)))
    counts["white"] = int(np.count_nonzero((s < 55) & (v >= 195)))
    counts["black"] = int(np.count_nonzero(v < 55))
    color, count = counts.most_common(1)[0]
    return color if count >= 0.60 * len(h) else None


def observation_names(visible, tracked, colors):
    """Use unique native names or uniquely observable category-and-color cues."""
    native = eligible_references(visible)
    if any(not category for category in tracked.values()):
        return {}
    by_category = defaultdict(set)
    for object_id, category in tracked.items():
        by_category[category].add(object_id)
    result = {}
    for track in visible:
        object_id, category = track.object_id, track.category
        if not category or tracked.get(object_id) != category:
            continue
        category_members = by_category[category]
        if len(category_members) == 1:
            result[object_id] = (native.get(object_id, category), "unique_recorded_category")
            continue
        color = colors.get(object_id)
        if color and all(
            colors.get(other) and colors[other] != color
            for other in category_members - {object_id}
        ):
            result[object_id] = (f"{color} {category}", "exact_mask_color_with_recorded_rivals")
    repeated = Counter(name for name, _ in result.values())
    return {object_id: pair for object_id, pair in result.items() if repeated[pair[0]] == 1}


@dataclass
class Support:
    area: int
    border: bool
    plain: np.ndarray
    trimmed: np.ndarray
    clean: np.ndarray
    mask: np.ndarray | None
    raw_cloud: np.ndarray | None
    clean_cloud: np.ndarray | None


def summarize_support(frame, depth, static, mask, config=CONFIG):
    area = int(np.count_nonzero(mask))
    if area < MIN_MASK_FRACTION * mask.size:
        raise RejectedCandidate("small_exact_mask")
    border = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    raw = surface_points(depth, mask, frame.inverse_intrinsics, config)
    radius, fence = D1_SPECS["primary"]
    clean = filtered_points(depth, mask, frame.inverse_intrinsics, config, radius=radius, fence=fence)
    return Support(
        area, border, raw.mean(axis=0), trimmed_position(raw), trimmed_position(clean),
        mask if static else None, raw if static else None, clean if static else None,
    )


def overlaps(support):
    return any(np.any(left.mask & right.mask) for left, right in combinations(support, 2))


def classify_static(task, support, config=CONFIG):
    if any(item.border for item in support):
        raise RejectedCandidate("image_boundary_support")
    if overlaps(support):
        raise RejectedCandidate("overlapping_exact_masks")
    if task == "T1":
        raw = surface_distance(*(cKDTree(item.raw_cloud) for item in support))
        clean = surface_distance(*(cKDTree(item.clean_cloud) for item in support))
        difference = abs(raw[0] - clean[0])
        if raw[0] <= 0 or clean[0] <= 0 or difference > max(0.5, 0.25 * clean[0]):
            raise RejectedCandidate("unstable_surface_distance")
        return f"{clean[0]:.2f}", {
            "value": clean[0],
            "unit": "m",
            "scale_status": NO_SCALE,
            "raw_distance_m": raw[0],
            "closest_points_camera_m": [point.tolist() for point in clean[1:]],
            "sensitivity_m": difference,
        }
    ordinary = [item.trimmed for item in support]
    clean = [item.clean for item in support]
    plain = [item.plain for item in support]
    if relative_direction(ordinary, config)[0] != relative_direction(clean, config)[0]:
        raise RejectedCandidate("unstable_robust_direction")
    answer, angle = relative_direction(clean, config)
    try:
        plain_label, _ = relative_direction(plain, config)
    except RejectedCandidate:
        plain_label = None
    if plain_label is not None and plain_label != answer:
        raise RejectedCandidate("conflicting_plain_direction")
    return answer, {
        "angle_deg": angle,
        "plain_answer": plain_label,
        "object_positions_camera_m": [point.tolist() for point in clean],
    }


def classify_motion(frames, support, config=MOTION_CONFIG):
    areas = [item.area for item in support]
    if min(areas) / max(areas) < 0.60 or any(item.border for item in support):
        raise RejectedCandidate("changing_or_boundary_support")
    start_pose = frames[0].c2w
    world = {
        name: [world_position(getattr(item, name), frame.c2w)
               for frame, item in zip(frames, support, strict=True)]
        for name in ("plain", "trimmed", "clean")
    }
    camera = {name: camera_coordinates(path, start_pose) for name, path in world.items()}
    answer, angle, distance, coherence = motion_direction(camera["clean"], config)
    if motion_direction(camera["trimmed"], config)[0] != answer:
        raise RejectedCandidate("unstable_robust_direction")
    try:
        plain_label = motion_direction(camera["plain"], CONFIG)[0]
    except RejectedCandidate:
        plain_label = None
    if plain_label is not None and plain_label != answer:
        raise RejectedCandidate("conflicting_plain_direction")
    return answer, {
        "angle_deg": angle,
        "horizontal_displacement_m": distance,
        "path_coherence": coherence,
        "displacement_camera_m": (camera["clean"][-1] - camera["clean"][0]).tolist(),
        "object_positions_world_m": [item.tolist() for item in world["clean"]],
        "plain_answer": plain_label,
        "area_ratio": min(areas) / max(areas),
    }


def make_record(clip, view, task, objects, frames, names, answer, measured):
    original = f"videos/{clip.video_digest}.mp4"
    key = cohort_key(original, task, objects, frames)
    ident = sha256(canonical(["r19-g2", key])).hexdigest()
    relative = [view.local_frame(frame) for frame in frames]
    origin = clip.frames[view.start].timestamp
    times = [clip.frames[frame].timestamp - origin for frame in frames]
    anchors = [frame for frame in view.anchors if frames[0] <= frame <= frames[-1]]
    if task in {"T1", "T2"} and anchors != list(frames):
        raise ValueError("Static candidate lacks exact sampled evidence")
    if task == "T3" and (not anchors or anchors[0] != frames[0] or anchors[-1] != frames[-1]):
        raise ValueError("Motion candidate lacks exact sampled endpoints")
    template = dict(zip(("a", "b", "c"), (name for name, _ in names)))
    if task == "T3":
        template.update(start=times[0], end=times[-1])
    else:
        template["time"] = times[0]
    row = {
        "id": f"{task.lower()}-r19-{ident}",
        "video_path": view.media,
        "task": task,
        "question": QUESTIONS[task].format(**template),
        "answer": answer,
        "answer_type": "numeric" if task == "T1" else "categorical",
        "metadata": {
            "frame_ids": relative, "timestamps_s": times, "object_ids": list(objects),
            "parent_video_path": original, "parent_frame_ids": list(frames),
            "parent_timestamps_s": [clip.frames[frame].timestamp for frame in frames],
            "sampled_exact_parent_frames": anchors, "view": view.name,
            "reference_evidence": [method for _, method in names],
            "annotation_status": "unreviewed_development_candidate",
            **measured,
        },
    }
    validate_record(row)
    return row


def cached_quality(row, diagnostic):
    """Rank existing rows from timing and geometry without reading review outcomes."""
    task = row["task"]
    timed, unit, _ = evidence(row)
    exact_count = len(set(row["metadata"]["frame_ids"]) & set(EVAL_FRAMES))
    stable, margin, distance_change = 0, 0.0, 0.0
    if task == "T1":
        difference = diagnostic["T1"]["absolute_relative_change"]
        stable = int(difference is not None and difference <= 0.25)
        distance_change = 1e9 if difference is None else difference
    if task in {"T2", "T3"}:
        readings = diagnostic["T2"] if task == "T2" else diagnostic["T3"]["results"]
        stable = sum(
            readings[key].get("answer") == row["answer"]
            for key in ("coordinate_median", "trimmed_mean", "trimmed_D1", "compact")
        )
        angle = row["metadata"]["angle_deg"]
        margin = (abs((angle + 45) % 90 - 45) if task == "T2"
                  else abs((angle + 90) % 90 - 45))
        if task == "T3":
            margin *= diagnostic["T3"]["area_ratio"]
            margin *= not diagnostic["T3"]["border_contact_change"]
    return (-timed, -exact_count, -stable, -margin, distance_change, priority(row["id"])), unit


def select_cached(rows, diagnostics):
    ordered = []
    for row in rows:
        quality, unit = cached_quality(row, diagnostics[row["id"]])
        if quality[0] < 0:
            ordered.append((quality, unit, row))
    picked = {}
    for _, unit, row in sorted(ordered, key=lambda item: item[0]):
        picked.setdefault(unit, row)
    return list(picked.values())


def generate(clip, render_views, rgb, tracked, original_keys):
    """Enumerate real static and motion opportunities on each exact-view clock."""
    rejections = {view.name: {task: Counter() for task in ("T1", "T2", "T3")}
                  for view in render_views}
    windows = {view.name: list(motion_windows(view, clip.frames)) for view in render_views}
    views_at = defaultdict(list)
    for view in render_views:
        for frame_id in view.anchors:
            if frame_id in clip.frames:
                views_at[frame_id].append(view)
            else:
                for task in ("T1", "T2"):
                    rejections[view.name][task]["no_exact_geometry_at_sample"] += 1
    full_motion = {frame for intervals in windows.values() for interval in intervals for frame in interval}
    chosen = {}
    supports = {}
    names_by_frame = {}

    def put(view, task, objects, frames, names, measure):
        counts = rejections[view.name][task]
        counts["evaluated_opportunities"] += 1
        key = cohort_key(render_views[0].media, task, objects, frames)
        if key in original_keys:
            counts["already_teacher_parent_semantics"] += 1
            return
        try:
            answer, details = measure()
        except RejectedCandidate as error:
            counts[str(error)] += 1
            return
        if key in chosen:
            counts["alternate_view_same_new_parent_semantics"] += 1
            return
        row = make_record(clip, view, task, objects, frames, names, answer, details)
        if row_key(row) != key:
            raise ValueError("Generated candidate parent key disagrees with its bound view")
        chosen[key] = row
        counts["new_candidates"] += 1

    for frame_id in sorted(set(views_at) | full_motion):
        frame = clip.frames[frame_id]
        depth = np.load(frame.depth, mmap_mode="r", allow_pickle=False)
        observations = clip.visible.get(frame_id, [])
        at_anchor = frame_id in views_at
        tracks = [track for track, _ in observations]
        names = {}
        masks = {}
        if at_anchor:
            colors = {}
            pixels = rgb[frame_id]
            for object_id, (_, path) in tracked[frame_id].items():
                mask = load_mask(path)
                if pixels.shape[:2] != mask.shape or depth.shape != mask.shape:
                    raise ValueError("RGB, mask and depth do not share the exact frame grid")
                masks[object_id] = mask
                colors[object_id] = color_word(pixels, mask)
            names = observation_names(
                tracks, {object_id: category for object_id, (category, _) in tracked[frame_id].items()},
                colors,
            )
            names_by_frame[frame_id] = names
        support = {}
        for track, observation in observations:
            object_id = track.object_id
            if frame_id not in full_motion and object_id not in names:
                continue
            mask = masks.get(object_id)
            if mask is None:
                mask = load_mask(observation.mask)
            if at_anchor and (tracked[frame_id].get(object_id, (None, None))[1] != observation.mask):
                raise ValueError("Exact geometry and tracker disagree on mask provenance")
            try:
                support[object_id] = summarize_support(frame, depth, at_anchor, mask)
            except RejectedCandidate:
                continue
        static_ids = sorted(names.keys() & support.keys())
        for view in views_at.get(frame_id, ()):
            for task, combinations_fn, role_count in (
                ("T1", combinations, 2), ("T2", permutations, 3),
            ):
                if len(static_ids) < role_count:
                    rejections[view.name][task]["insufficient_named_geometry_contexts"] += 1
                for objects in combinations_fn(static_ids, role_count):
                    put(
                        view, task, objects, (frame_id,), [names[key] for key in objects],
                        lambda: classify_static(task, [support[key] for key in objects]),
                    )
        for item in support.values():
            item.mask = item.raw_cloud = item.clean_cloud = None
        if frame_id in full_motion:
            supports[frame_id] = support

    for view in render_views:
        if not windows[view.name]:
            rejections[view.name]["T3"]["no_exact_native_endpoint_window"] += 1
        for frame_ids in windows[view.name]:
            first, last = frame_ids[0], frame_ids[-1]
            exact = [index for index in view.anchors if first <= index <= last]
            names = names_by_frame[first]
            if not names:
                rejections[view.name]["T3"]["no_named_target_at_start"] += 1
            for object_id, name in sorted(names.items()):
                if any(object_id not in supports[index] for index in frame_ids):
                    rejections[view.name]["T3"]["missing_interior_or_endpoint_support"] += 1
                    continue
                if any(names_by_frame[index].get(object_id) != name for index in exact):
                    rejections[view.name]["T3"]["changing_sampled_reference"] += 1
                    continue
                frames = [clip.frames[index] for index in frame_ids]
                support = [supports[index][object_id] for index in frame_ids]
                put(view, "T3", (object_id,), frame_ids, [name], lambda: classify_motion(frames, support))
    return list(chosen.values()), rejections
