"""Replay the registered r18 geometry contrasts using existing method caches."""

import json
import os
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
from pathlib import Path
from subprocess import run as run_command
from time import monotonic

import cv2
import numpy as np
from course_r16_counts import canonical, evidence
from course_r17_production import _run_teacher, _verify_tree
from course_r17_selection import selection_digest
from course_r18_geometry import (
    CROPS,
    D1_SPECS,
    SHORT_FRAMES,
    backproject,
    compact_points,
    compare_answer,
    filtered_points,
    find_short_view,
    motion_clusters,
    motion_result,
    suppress,
    threshold_results,
    trimmed_position,
    visible_color_support,
    world_position,
)
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree
from spatial_pipeline.config import FuserConfig
from spatial_pipeline.contracts import FrameDepth, FramePose
from spatial_pipeline.modules.fuser import align_geometry
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.dataset import read_json as read
from spatial_pipeline.qa.geometry import (
    RejectedCandidate,
    camera_coordinates,
    relative_direction,
    surface_distance,
    surface_points,
)
from spatial_pipeline.qa.source import load_clip, load_mask

STATIONARY = "Inapplicable: stationary object"
ESTIMATORS = ("mean", "coordinate_median", "trimmed_mean", "trimmed_D1", "compact")
MOTION_ESTIMATORS = ("D0", *ESTIMATORS)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check(receipt):
    run_command(["sha256sum", "--strict", "--quiet", "-c", str(receipt)], check=True)


def assert_equal(actual, expected, message):
    if actual != expected:
        raise ValueError(message)


def store_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def load_cohort(prior):
    # Verify the sealed method assets before accepting source paths or question keys.
    method = prior / "qa/method-01"
    check(prior / "locks/method-01.sha256")
    check(method / "verified.sha256")
    frozen = read(method / "freeze.json")
    batch = read(method / "batch.json")
    rows = batch["selected"]["M0"]
    sources = read(method / "sources.json")
    assert_equal(sha256(canonical(sources)).hexdigest(), frozen["sources"], "Source roster changed")
    assert_equal(selection_digest(batch), frozen["pin"], "Method selection changed")
    assert_equal(sorted(source["slot"] for source in sources.values()), list(range(1, 6)), "Not five method caches")
    assert_equal(sorted(int(slot) for slot in batch["completed"]), list(range(1, 6)), "Method status changed")
    assert_equal(len(batch["registry"]["positions"]), 6, "Method roster changed")
    assert_equal(Counter(row["task"] for row in rows), {"T1": 67, "T2": 14, "T3": 199, "T4": 5}, "M0 row count changed")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Original M0 ID is not unique")
    for video, cache in sources.items():
        root = Path(cache["root"]).resolve(strict=True)
        if not root.is_relative_to(prior / "stock" / f"slot-{cache['slot']:02d}" / "course-output/clips"):
            raise ValueError("Cache crosses the registered method boundary")
        assert_equal(video, f"videos/{cache['tree']['video.mp4']}.mp4", "Video association changed")
    if not all(row["video_path"] in sources for row in rows):
        raise ValueError("M0 row lacks an admitted method cache")
    return rows, sources


def reviewed_controls(prior, rows):
    book = prior / "books/method-01-v1"
    check(book / "closed.sha256")
    check(book / "ready.sha256")
    ledger = read(book / "private.json")
    motion = {row["id"]: row for row in rows if row["task"] == "T3"}
    assert_equal(set(ledger["ratings"]), {row["id"] for row in rows}, "Judgment set changed")

    reader_proofs = {}
    for directory in sorted((prior / "study/m01").glob("pack-???")):
        tech = directory / "technical"
        check(tech / "sealed.sha256")
        technical = read(tech / "verified.json")["items"]
        film = {}
        for role in ("primary", "independent"):
            root = directory / role
            check(root / "map.sha256")
            check(root / "film/seal.sha256")
            mapping = read(root / "map.json")
            results = read(root / "film/locked.json")["answers"]
            film[role] = {
                mapping["study"][item["alias"]]["id"]: (
                    item["status"], item["judgment"], mapping["reader"],
                    digest(root / "film/locked.json"),
                )
                for item in results
            }
        assert_equal(set(technical), set(film["primary"]), "Technical controls changed")
        assert_equal(set(technical), set(film["independent"]), "Reader coverage changed")
        for qa_id, entry in technical.items():
            if qa_id in reader_proofs:
                raise ValueError("Duplicate historical review")
            reader_proofs[qa_id] = {
                "technical": entry["judgment"],
                **{role: film[role][qa_id] for role in film},
            }

    controls = {}
    for qa_id, row in motion.items():
        rating = ledger["ratings"][qa_id]
        if rating not in {"K", "X"}:
            continue
        proofs = reader_proofs[qa_id]
        if proofs["primary"][2] == proofs["independent"][2]:
            raise ValueError("Historical controls require separate readers")
        expected = row["answer"] if rating == "K" else STATIONARY
        if proofs["technical"] != expected or any(
            proofs[role][:2] != ("judged", expected) for role in ("primary", "independent")
        ):
            if rating == "K":
                raise ValueError("A prior K lacks its original matched film judgments")
            continue
        if rating == "K" and ledger["binding"][qa_id]["status"] != "confirmed":
            raise ValueError("A prior T3 K lacks its original independent localization check")
        controls[qa_id] = {"state": "moving" if rating == "K" else "stationary", "proof": proofs}
    return controls


def obtain_shared_scale(clip, metadata, tree):
    """Accept the native evaluator's exact inputs from a sealed direct cache."""
    out = {"status": "unavailable", "reference_depth_frames": 0, "reference_intrinsics_frames": 0}
    frames = metadata["frames"]
    if metadata["geometry"].get("fuser_method") != "direct":
        out["reason"] = "original_pose_not_attested_as_unscaled_direct"
        return out, {}
    depths, poses = [], []
    for row in frames:
        frame_id = row["frame_id"]
        path = f"pose/frame_{frame_id:06d}_reference_depth.npy"
        out["reference_depth_frames"] += path in tree
        native_k = row.get("reference_intrinsics")
        authentic_k = metadata["geometry"].get("reference_intrinsics_source") == "da3_nested/native_rgb"
        if native_k is not None and authentic_k:
            k = np.asarray(native_k)
            if k.shape == (3, 3) and np.isfinite(k).all() and abs(np.linalg.det(k)) > 1e-12:
                out["reference_intrinsics_frames"] += 1
                intrinsics = tuple(tuple(value for value in line) for line in native_k)
                poses.append(FramePose(
                    frame_id,
                    tuple(tuple(line) for line in row["T_world_from_camera"]),
                    clip.metadata.parent / path,
                    intrinsics,
                ))
                depths.append(FrameDepth(
                    frame_id, clip.frames[frame_id].depth, tuple(tuple(line) for line in row["intrinsics"])
                ))
    if out["reference_depth_frames"] != len(frames):
        out["reason"] = "missing_registered_da3_depth"
        return out, {}
    if out["reference_intrinsics_frames"] != len(frames):
        out["reason"] = "native_da3_intrinsics_missing"
        return out, {}
    try:
        aligned = align_geometry(
            depths, poses, FuserConfig("shared_scale", {"sample_stride": 8, "max_relative_error": 0.2})
        )
    except (ValueError, np.linalg.LinAlgError):
        out["reason"] = "teacher_relative_geometry_check_failed"
        out["status"] = "rejected"
        return out, {}
    out["status"] = "compatible"
    return out, {geometry.frame_id: np.asarray(geometry.T_world_from_camera) for geometry in aligned}


def numerical_checks(actual, expected, detail):
    if not np.allclose(actual, expected, atol=1e-7, rtol=1e-7):
        raise ValueError(f"D0 recheck disagreed with frozen evidence for {detail}")


def point_summary(points, mask, depth, frame, config, shared_pose, need_distance):
    image_stats = visible_color_support(mask)
    main = None
    distance_trees = {"D0": cKDTree(points)} if need_distance else {}
    d1_variants = D1_SPECS if need_distance else {"primary": D1_SPECS["primary"]}
    for name, (radius, fence) in d1_variants.items():
        try:
            cleaned = filtered_points(
                depth, mask, frame.inverse_intrinsics, config, radius=radius, fence=fence
            )
        except RejectedCandidate:
            continue
        if name == "primary":
            main = cleaned
        if need_distance:
            distance_trees[name] = cKDTree(cleaned)
    try:
        patch = compact_points(depth, mask, frame.inverse_intrinsics, config)
    except RejectedCandidate:
        patch = None
    position_camera = {
        "mean": points.mean(axis=0),
        "coordinate_median": np.median(points, axis=0),
        "trimmed_mean": trimmed_position(points),
        "trimmed_D1": None if main is None else trimmed_position(main),
        "compact": None if patch is None else trimmed_position(patch),
    }
    positions = {
        name: None if position is None else world_position(position, frame.c2w)
        for name, position in position_camera.items()
    }
    positions["D3"] = None if shared_pose is None else world_position(position_camera["mean"], shared_pose)
    return {
        "world": positions, "camera_median_depth": float(position_camera["coordinate_median"][2]),
        "area": image_stats[0], "border": image_stats[1], "trees": distance_trees,
    }


def lookup_trees(cache, first, second):
    all_distances = {}
    all_endpoints = {}
    for key in ("D0", *D1_SPECS):
        if key in cache[first]["trees"] and key in cache[second]["trees"]:
            result = surface_distance(cache[first]["trees"][key], cache[second]["trees"][key])
            all_distances[key] = result[0]
            all_endpoints[key] = np.array(result[1:])
        else:
            all_distances[key] = None
    original = all_distances["D0"]
    cleaned = all_distances["primary"]
    both = [all_distances[k] for k in D1_SPECS if k != "primary"]
    distance_range = None
    if all(value is not None for value in both) and cleaned is not None:
        distance_range = {
            "around_D0": max(abs(value - original) for value in both),
            "around_D1": max(abs(value - cleaned) for value in both),
        }
    return {
        "distances": all_distances,
        "primary_minus_D0": None if cleaned is None else cleaned - original,
        "absolute_relative_change": None if cleaned is None or original <= 0 else abs(cleaned - original) / original,
        "endpoint_shift": None if cleaned is None else np.linalg.norm(
            all_endpoints["primary"] - all_endpoints["D0"], axis=1
        ).tolist(),
        "variant_distance_envelope": distance_range,
    }


def relative_result(points, c2w, config):
    if any(point is None for point in points):
        return {"status": "unknown", "reason": "insufficient_position_support"}
    try:
        answer, angle = relative_direction(camera_coordinates(points, c2w), config)
    except RejectedCandidate as error:
        return {"status": "rejected", "reason": str(error)}
    return {"status": "answered", "answer": answer, "angle_deg": angle}


def scene_registration(cache, keys, frozen_static, config, start_pose):
    """Use another independently fixed target only on overlapping observed frames."""
    first, last = keys[0][0], keys[-1][0]
    target = keys[0][1]
    anchor_options = []
    for interval in frozen_static:
        anchor = interval["target"]
        if anchor == target or interval["first"] > first or interval["last"] < last:
            continue
        anchor_keys = [(frame, anchor) for frame, _ in keys]
        if not all(key in cache for key in anchor_keys):
            continue
        for key in anchor_keys:
            if cache[key]["world"]["trimmed_D1"] is None:
                break
        else:
            target_depth = [cache[key]["camera_median_depth"] for key in keys]
            anchor_depth = [cache[key]["camera_median_depth"] for key in anchor_keys]
            if all(1 / 1.5 <= z_a / z <= 1.5 for z_a, z in zip(anchor_depth, target_depth, strict=True)):
                mismatch = float(np.median(np.abs(np.asarray(anchor_depth) - target_depth)))
                anchor_options.append((mismatch, anchor, tuple(anchor_keys)))
    if not anchor_options:
        return {"status": "unknown", "reason": "no_co_visible_independent_static_anchor"}
    _, _, anchor_keys = min(anchor_options)
    target_positions = [cache[key]["world"]["trimmed_D1"] for key in keys]
    if any(item is None for item in target_positions):
        return {"status": "unknown", "reason": "insufficient_position_support"}
    anchor_positions = np.asarray([cache[key]["world"]["trimmed_D1"] for key in anchor_keys])
    corrected = target_positions - (anchor_positions - anchor_positions[0])
    return motion_result(corrected, start_pose, config)


def motion_checks(row, frame_keys, cache, clip, config, frozen_static, scaled_poses):
    baseline = np.asarray(row["metadata"]["object_positions_world_m"])
    first = frame_keys[0][0]
    start_pose = clip.frames[first].c2w
    positions = [cache[key]["world"]["D0"] for key in frame_keys]
    numerical_checks(positions, baseline, "T3")
    original = row["answer"]
    results = {
        name: motion_result([cache[key]["world"][name] for key in frame_keys], start_pose, config)
        for name in MOTION_ESTIMATORS
    }
    assert_equal(results["D0"]["answer"], original, "T3 teacher motion changed")
    results.update(threshold_results(baseline, start_pose, config))
    if scaled_poses:
        results["D3_shared_scale"] = motion_result(
            [cache[key]["world"]["D3"] for key in frame_keys], scaled_poses[first], config
        )
    areas = [cache[key]["area"] for key in frame_keys]
    area_ratio = min(areas) / max(areas)
    edge_changes = len({cache[key]["border"] for key in frame_keys}) > 1
    area_flag = area_ratio < 0.60
    robust_state = compare_answer(results["trimmed_D1"], original)
    robust_changed = None if robust_state == "unknown" else robust_state != "same"
    results["area_only"] = suppress(results["D0"], area_flag)
    results["border_only"] = suppress(results["D0"], edge_changes)
    results["area_and_border"] = suppress(results["D0"], area_flag and edge_changes)
    combined_proxy = (area_flag or edge_changes) and robust_changed
    results["visible_change_and_robust"] = suppress(results["D0"], combined_proxy)
    relative = scene_registration(cache, frame_keys, frozen_static, config, start_pose)
    results["static_anchor_relative"] = relative
    results["combined_with_static_anchor"] = (
        relative.copy() if relative["status"] == "unknown" else suppress(relative, combined_proxy)
    )
    return {"area_ratio": area_ratio, "border_contact_change": edge_changes, "results": results}


def local_features(orb, mask, image_path):
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("L"))
    if image.shape != mask.shape:
        raise ValueError("Geometry image and mask grid differ")
    clean_mask = binary_erosion(mask, iterations=2).astype(np.uint8) * 255
    return orb.detectAndCompute(image, clean_mask)


def feature_matches(first, last):
    if first[1] is None or last[1] is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    def ratio(query, train):
        return {
            pair[0].queryIdx: pair[0].trainIdx
            for pair in matcher.knnMatch(query, train, k=2)
            if len(pair) == 2 and pair[0].distance < 0.7 * pair[1].distance
        }
    forward = ratio(first[1], last[1])
    reverse = ratio(last[1], first[1])
    return [
        (first[0][i].pt, last[0][j].pt) for i, j in forward.items() if reverse.get(j) == i
    ]


def common_surface_displacement(matches, first, last, first_mask, last_mask):
    """Reproject locally matched points and return their estimated displacement."""
    if len(matches) < 4:
        return {"status": "too_few_reciprocal_matches"}
    points = np.asarray(matches, dtype=np.float32)
    cv2.setRNGSeed(42)
    _, inliers = cv2.estimateAffinePartial2D(
        np.ascontiguousarray(points[:, 0]), np.ascontiguousarray(points[:, 1]),
        method=cv2.RANSAC, ransacReprojThreshold=4,
    )
    if inliers is None:
        return {"status": "no_affine_inliers"}
    coordinates = np.rint(points[inliers[:, 0] != 0]).astype(int)
    # Maintain one advertised pair per native pixel on each image.
    unique = []
    used_first, used_last = set(), set()
    for a, b in coordinates:
        a, b = tuple(a), tuple(b)
        if a in used_first or b in used_last:
            continue
        used_first.add(a)
        used_last.add(b)
        unique.append((a, b))
    if len(unique) < 4:
        return {"status": "too_few_affine_inliers"}
    locations = np.asarray(unique)
    worlds = []
    jointly_valid = np.ones(len(locations), dtype=bool)
    for side, (frame, mask) in enumerate(((first, first_mask), (last, last_mask))):
        depth = np.load(frame.depth, mmap_mode="r", allow_pickle=False)
        columns, rows = locations[:, side].T
        if (
            (rows < 0).any() or (rows >= depth.shape[0]).any()
            or (columns < 0).any() or (columns >= depth.shape[1]).any()
        ):
            raise ValueError("Image feature outside the native raster")
        z = depth[rows, columns]
        jointly_valid &= mask[rows, columns] & np.isfinite(z) & (z > 0)
        points_camera = backproject(depth, frame.inverse_intrinsics, rows, columns)
        worlds.append(world_position(points_camera, frame.c2w))
    if jointly_valid.sum() < 4:
        return {"status": "too_few_depth_supported_inliers"}
    shifts = worlds[1][jointly_valid] - worlds[0][jointly_valid]
    return {
        "status": "measured", "points": int(jointly_valid.sum()),
        "median_shift": np.median(shifts, axis=0).tolist(),
        "median_point_displacement": float(np.median(np.linalg.norm(shifts, axis=1))),
    }


def references_for(clip, rows, controls):
    return [
        {
            "slot": None, "id": row["id"], "target": row["metadata"]["object_ids"][0],
            "first": row["metadata"]["frame_ids"][0], "last": row["metadata"]["frame_ids"][-1],
            "state": controls[row["id"]]["state"],
        }
        for row in rows if row["id"] in controls and row["video_path"] == f"videos/{clip.video_digest}.mp4"
    ]


def surface_controls(clip, metadata, rows, cache, observations, controls, config):
    """Compare cached centroid motion to matched surfaces on independently read objects."""
    rgb = {row["frame_id"]: clip.metadata.parent / row["image_path"] for row in metadata["frames"]}
    orb = cv2.ORB_create(nfeatures=512)
    features = {}
    frames = clip.frames
    results = {}
    for row in rows:
        if row["id"] not in controls:
            continue
        meta = row["metadata"]
        target = meta["object_ids"][0]
        sequence = [(frame, target) for frame in meta["frame_ids"]]
        first_index = sequence[0][0]
        def get(key):
            if key not in features:
                mask = load_mask(observations[key].mask)
                features[key] = (local_features(orb, mask, rgb[key[0]]), mask)
            return features[key]
        feature_a, mask_a = get(sequence[0])
        paired = []
        tracked_shift = [np.zeros(3)]
        for key in sequence[1:]:
            frame_index = key[0]
            feature_b, mask_b = get(key)
            keypoint_pairs = feature_matches(feature_a, feature_b)
            measurement = common_surface_displacement(
                keypoint_pairs, frames[first_index], frames[frame_index], mask_a, mask_b
            )
            measurement["frame"] = frame_index
            positions = {
                name: (cache[sequence[0]]["world"][name], cache[key]["world"][name])
                for name in MOTION_ESTIMATORS
            }
            measurement["centroid_displacement"] = {
                name: None if a is None or b is None else float(np.linalg.norm(b - a))
                for name, (a, b) in positions.items()
            }
            paired.append(measurement)
            tracked_shift.append(measurement.get("median_shift"))
        result = motion_result(tracked_shift, frames[first_index].c2w, config)
        results[row["id"]] = {"pair_checks": paired, "independent_surface_motion": result}
    return results


def evaluate_cache(source, rows, controls, config):
    start = monotonic()
    root = Path(source["root"])
    tree = source["tree"]
    _verify_tree(root, tree)
    clip = load_clip(root / "metadata.json", root / "video.mp4")
    assert_equal(digest(clip.metadata), tree["metadata.json"], "Geometry metadata changed")
    assert_equal(clip.video_digest, tree["video.mp4"], "Geometry video's bytes changed")
    assert_equal(list(clip.frames), list(range(0, 450, 15)), "Geometry frame lattice changed")
    assert_equal(clip.duration, 30.0, "Baseline clip no longer 30 seconds")
    replay = _run_teacher(clip, config)
    native = {row["id"]: canonical(row) for task in TASKS for row in replay.records[task]}
    assert_equal(native, {row["id"]: canonical(row) for row in rows}, "M0 full canonical replay differed")

    metadata = read(clip.metadata)
    d3_status, scaled_poses = obtain_shared_scale(clip, metadata, tree)
    retained_references = references_for(clip, rows, controls)
    for ref in retained_references:
        ref["slot"] = source["slot"]
    frozen_static = [ref for ref in retained_references if ref["state"] == "stationary"]

    observations = {
        (obs.frame_id, track.object_id): obs for track in clip.tracks for obs in track.observations
    }
    required = defaultdict(set)
    needs_distance = set()
    t1_by_frame = defaultdict(list)
    for row in rows:
        meta = row["metadata"]
        for frame_id in meta["frame_ids"]:
            required[frame_id].update(meta["object_ids"])
            if row["task"] == "T1":
                needs_distance.update((frame_id, target) for target in meta["object_ids"])
                t1_by_frame[frame_id].append(row)

    cache = {}
    values = defaultdict(dict)
    for frame_id, object_ids in required.items():
        # Retain only scalar statistics after the frame's distance queries.
        frame = clip.frames[frame_id]
        if frame.depth.relative_to(root).as_posix() not in tree:
            raise ValueError("Unregistered original depth path")
        depth = np.load(frame.depth, mmap_mode="r", allow_pickle=False)
        for object_id in sorted(object_ids):
            key = frame_id, object_id
            obs = observations[key]
            if obs.mask.relative_to(root).as_posix() not in tree:
                raise ValueError("Unregistered original mask path")
            mask = load_mask(obs.mask)
            points = surface_points(depth, mask, frame.inverse_intrinsics, config)
            summary = point_summary(
                points, mask, depth, frame, config, scaled_poses.get(frame_id), key in needs_distance
            )
            summary["world"]["D0"] = obs.world
            if obs.world is not None:
                numerical_checks(summary["world"]["mean"], obs.world, "plain visible-surface mean")
            cache[key] = summary
        for row in t1_by_frame[frame_id]:
            keys = [(frame_id, object_id) for object_id in row["metadata"]["object_ids"]]
            result = lookup_trees(cache, *keys)
            numerical_checks(result["distances"]["D0"], row["metadata"]["value"], "T1 distance")
            values[row["id"]]["T1"] = result
        for object_id in object_ids:
            cache[frame_id, object_id].pop("trees")

    for row in rows:
        meta = row["metadata"]
        if row["task"] == "T2":
            frame_id = meta["frame_ids"][0]
            keys = [(frame_id, item) for item in meta["object_ids"]]
            pose = clip.frames[frame_id].c2w
            results = {
                name: relative_result([cache[key]["world"][name] for key in keys], pose, config)
                for name in MOTION_ESTIMATORS
            }
            assert_equal(results["D0"]["answer"], row["answer"], "T2 teacher direction changed")
            numerical_checks(results["D0"]["angle_deg"], meta["angle_deg"], "T2 angle")
            if scaled_poses:
                results["D3_shared_scale"] = relative_result(
                    [cache[key]["world"]["D3"] for key in keys], scaled_poses[frame_id], config
                )
            values[row["id"]]["T2"] = results
        if row["task"] == "T3":
            keys = [(index, meta["object_ids"][0]) for index in meta["frame_ids"]]
            values[row["id"]]["T3"] = motion_checks(
                row, keys, cache, clip, config, frozen_static, scaled_poses
            )

    rigid_results = surface_controls(clip, metadata, rows, cache, observations, controls, config)
    for ident, result in rigid_results.items():
        values[ident]["T3"]["results"]["matched_surface"] = result["independent_surface_motion"]
        values[ident]["matched_surface"] = result

    for row in rows:
        ident, task = row["id"], row["task"]
        status, crop = find_short_view(task, row["metadata"]["frame_ids"])
        values[ident].update({
            "id": ident, "slot": source["slot"], "task": task, "original": row["answer"],
            "evidence_unit": evidence(row)[1], "short_view": status, "crop": crop,
        })
    _verify_tree(root, tree)
    return {
        "slot": source["slot"], "D3": d3_status, "reference_controls": retained_references,
        "elapsed_seconds": monotonic() - start,
        "rows": [values[row["id"]] for row in rows],
    }


def quantiles(values):
    array = np.asarray([value for value in values if value is not None], dtype=float)
    if not len(array):
        return {"n": 0}
    median, q90, maximum = np.quantile(array, (0.5, 0.9, 1.0))
    return {"n": len(array), "median": float(median), "p90": float(q90), "max": float(maximum)}


def summarize_t1(rows):
    data = [row["T1"] for row in rows if row["task"] == "T1"]
    envelopes = [line["variant_distance_envelope"] for line in data if line["variant_distance_envelope"]]
    return {
        "rows": len(data),
        "available": {
            name: sum(item["distances"][name] is not None for item in data) for name in ("D0", *D1_SPECS)
        },
        "absolute_change": quantiles(
            abs(item["primary_minus_D0"]) for item in data if item["primary_minus_D0"] is not None
        ),
        "absolute_relative_change": quantiles(item["absolute_relative_change"] for item in data),
        "largest_closest_point_shift": quantiles(
            max(item["endpoint_shift"]) for item in data if item["endpoint_shift"] is not None
        ),
        "perturbation_envelopes": {
            name: quantiles(item[name] for item in envelopes) for name in ("around_D0", "around_D1")
        },
        "pairs_smaller_envelope_near_D1": sum(line["around_D1"] < line["around_D0"] for line in envelopes),
    }


def directional_summary(rows, task):
    by_variant = defaultdict(Counter)
    for row in rows:
        if row["task"] != task:
            continue
        outcomes = row["T2"] if task == "T2" else row["T3"]["results"]
        for name, result in outcomes.items():
            by_variant[name][compare_answer(result, row["original"])] += 1
            if result.get("reason"):
                by_variant[name][result["reason"]] += 1
    return {
        name: {
            "outcomes": {key: counter[key] for key in ("same", "changed", "rejected", "unknown")},
            "diagnostics": dict(counter - Counter({key: counter[key] for key in ("same", "changed", "rejected", "unknown")})),
        }
        for name, counter in by_variant.items()
    }


def summarize_surface(rows, controls):
    by_state = {}
    for state in ("moving", "stationary"):
        relevant = [
            row["matched_surface"] for row in rows
            if row.get("matched_surface") and controls[row["id"]]["state"] == state
        ]
        attempts = [pair for row in relevant for pair in row["pair_checks"]]
        measured = [item for item in attempts if item["status"] == "measured"]
        by_state[state] = {
            "reference_rows": len(relevant),
            "image_pair_attempts": len(attempts),
            "image_pair_outcomes": dict(Counter(item["status"] for item in attempts)),
            "matched_pair_point_displacement": quantiles(item["median_point_displacement"] for item in measured),
            "paired_centroid_displacement": {
                name: quantiles(item["centroid_displacement"][name] for item in measured)
                for name in MOTION_ESTIMATORS
            },
            "all_reference_centroid_displacement": {
                name: quantiles(item["centroid_displacement"][name] for item in attempts)
                for name in MOTION_ESTIMATORS
            },
        }
    return by_state


def group_outcomes(rows, refs):
    identity = {row["id"]: row for row in rows}
    output = {}
    for state in ("stationary", "moving"):
        refs_type = [row for row in refs if row["state"] == state]
        variants = directional_summary([identity[row["id"]] for row in refs_type], "T3")
        groups = motion_clusters(refs_type)
        success = "rejected" if state == "stationary" else "same"
        for variant, statistics in variants.items():
            outcomes = [
                [compare_answer(identity[entry["id"]]["T3"]["results"][variant], identity[entry["id"]]["original"])
                 for entry in group]
                for group in groups
            ]
            statistics["all_windows_pass_groups"] = sum(
                all(result == success for result in group) for group in outcomes
            )
            statistics["groups_with_unknown_window"] = sum("unknown" in group for group in outcomes)
        output[state] = {
            "reference_rows": len(refs_type), "source_count": len({ref["slot"] for ref in refs_type}),
            "connected_source_target_groups": len(groups), "variants": variants,
        }
    return output


def summarize_alignment(packs):
    by_slot = []
    for pack in packs:
        for task in TASKS:
            rows = [row for row in pack["rows"] if row["task"] == task]
            statuses = defaultdict(list)
            for row in rows:
                statuses[row["short_view"]].append(row)
            by_slot.append({
                "slot": pack["slot"], "task": task, "rows": len(rows),
                "query_partition": dict(Counter(row["short_view"] for row in rows)),
                "all_units": len({row["evidence_unit"] for row in rows}),
                "exact_rows": len(statuses["exact"]),
                "exact_units": len({row["evidence_unit"] for row in statuses["exact"]}),
                "in_crop_per_view": [
                    sum(row["crop"] == i for row in rows) for i in range(len(CROPS))
                ],
            })
    return {
        "conditional_sampler": list(SHORT_FRAMES), "crops": [list(crop) for crop in CROPS],
        "sources": by_slot,
        "T3_sources_with_exact_pair": sum(row["task"] == "T3" and row["exact_rows"] > 0 for row in by_slot),
        "status": "metadata_only_formal_loader_unverified",
    }


def run(prior, output):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use the registered CPU-only environment")
    prior = prior.resolve(strict=True)
    output = output.resolve(strict=True)
    study = output.parent
    if (
        prior.name != "20261231-course-04-r16-02"
        or not output.name.startswith("attempt-") or study.name != "geometry"
        or study.parent.name != "20270101-course-04-r18-01"
        or study.parent.parent != prior.parent
    ):
        raise ValueError("Expected the frozen method run and new private r18 directory")
    check(study / "preregistration.sha256")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    clock = monotonic()
    rows, sources = load_cohort(prior)
    controls = reviewed_controls(prior, rows)
    config = QAConfig(max_samples_per_task=dict.fromkeys(TASKS, len(rows)))
    by_source = defaultdict(list)
    for row in rows:
        by_source[row["video_path"]].append(row)
    all_packs = []
    for video, source in sorted(sources.items(), key=lambda pair: pair[1]["slot"]):
        result = evaluate_cache(source, by_source[video], controls, config)
        store_json(output / f"paired-slot-{source['slot']:02d}.json", result)
        print(f"Method slot {source['slot']} checked with {len(result['rows'])} rows", flush=True)
        all_packs.append(result)

    results = [row for pack in all_packs for row in pack["rows"]]
    refs = [row for pack in all_packs for row in pack["reference_controls"]]
    pending = {
        "evidence": "Authenticated r16 M0 methodology caches",
        "completed_inputs": len(all_packs), "failed_inputs_with_unknown_yield": 1,
        "teacher_replayed_rows": dict(Counter(row["task"] for row in results)),
        "T1": summarize_t1(results),
        "T2": directional_summary(results, "T2"),
        "T3": directional_summary(results, "T3"),
        "historical_control_groups": group_outcomes(results, refs),
        "same_surface_diagnostics": summarize_surface(results, controls),
        "D3_availability": [{"slot": pack["slot"], **pack["D3"]} for pack in all_packs],
        "B5": summarize_alignment(all_packs),
        "elapsed_seconds": monotonic() - clock,
        "worker_seconds_by_slot": [round(pack["elapsed_seconds"], 3) for pack in all_packs],
    }
    store_json(output / "independent-control-join.json", controls)
    store_json(output / "aggregate.json", pending)
    print(f"Replayed {len(results)} rows using {len(all_packs)} method inputs", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("method_run", type=Path)
    parser.add_argument("private_output", type=Path)
    args = parser.parse_args()
    run(args.method_run, args.private_output)
