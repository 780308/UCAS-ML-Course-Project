"""Run the registered r19 generation study on the five r16 method clips."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from time import monotonic

import av
import cv2
import numpy as np
import scipy

from course_r16_counts import canonical, evidence, reservoir
from course_r17_production import STOCK_CAP, _run_teacher, _verify_tree
from course_r18_geometry_run import assert_equal, digest, load_cohort, store_json
from course_r19_generation import generate, priority, row_key, select_cached, views
from course_r19_generation_media import build_media
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.dataset import portable_path, read_json
from spatial_pipeline.qa.source import load_clip, phrase

RUN_ID = "20270101-course-04-r19-01"
PRIOR_ID = "20261231-course-04-r16-02"
GEOMETRY_ID = "20270101-course-04-r18-01"
DRAW_TASKS = {"T2": 0, "T3": 1, "T1": 2}
REVIEW_LIMIT = 3


def verified_registration(run_dir, prior):
    receipt = run_dir / "plans/prereg.sha256"
    approved = {
        run_dir / "plans/protocol.md",
        prior / "qa/method-01/verified.sha256",
    }
    entries = {}
    for line in receipt.read_text().splitlines():
        value, name = line.split("  ", 1)
        path = Path(name)
        if path in approved:
            entries[path] = value
    if entries.keys() != approved or any(digest(path) != value for path, value in entries.items()):
        raise ValueError("Method generation registration or r16 receipt changed")


def geometry_rows(path, rows, slot):
    frozen = read_json(path)
    source = frozen["rows"]
    assert_equal(frozen["slot"], slot, "r18 geometry slot changed")
    mapping = {row["id"]: row for row in source}
    assert_equal(len(mapping), len(source), "r18 geometry duplicated a parent")
    assert_equal(set(mapping), {row["id"] for row in rows}, "r18 geometry parent membership changed")
    for row in rows:
        record = mapping[row["id"]]
        assert_equal(
            (record["slot"], record["task"], record["evidence_unit"], record["original"]),
            (slot, row["task"], evidence(row)[1], row["answer"]),
            "r18 geometry parent join changed",
        )
    return mapping


def tracking_index(clip, root, tree):
    """Index only genuine sampled observations with matching parent PTS."""
    data = read_json(root / "tracking.json")
    frame_timing = {frame["frame_id"]: frame["timestamp_s"] for frame in data["frames"]}
    assert_equal(len(data["frames"]), 150, "Tracking receipt is not the expected clock")
    assert_equal(list(frame_timing), list(range(0, 450, 3)), "Tracking frame lattice changed")
    for frame_id, time in frame_timing.items():
        if abs(time - clip.pts_origin - frame_id / 15) > 1e-6:
            raise ValueError("Tracking PTS disagrees with the parent clock")
    result = {frame_id: {} for frame_id in clip.frames}
    seen = set()
    for track in data["tracks"]:
        object_id = track["object_id"]
        if object_id in seen:
            raise ValueError("Tracking data changed object identity")
        seen.add(object_id)
        category = phrase(track.get("semantic_concept"))
        for obs in track["observations"]:
            frame_id = obs["frame_id"]
            if frame_id not in result:
                continue
            path = portable_path(obs["mask_path"])
            if (
                path.as_posix() not in tree or object_id in result[frame_id]
                or abs(obs["timestamp_s"] - frame_timing[frame_id]) > 1e-6
            ):
                raise ValueError("Tracking observation lacks exact time or sealed mask")
            result[frame_id][object_id] = (category, root / path)
    return result


def verify_cache(source):
    root = Path(source["root"])
    tree = source["tree"]
    _verify_tree(root, tree)
    clip = load_clip(root / "metadata.json", root / "video.mp4")
    assert_equal(clip.metadata_digest, tree["metadata.json"], "Geometry metadata changed")
    assert_equal(clip.video_digest, tree["video.mp4"], "Parent media changed")
    assert_equal(list(clip.frames), list(range(0, 450, 15)), "Geometry lattice changed")
    assert_equal(clip.duration, 30.0, "Parent no longer has a 30-second duration")
    for frame_id, frame in clip.frames.items():
        if abs(frame.timestamp - frame_id / 15) > 1e-6 or frame.depth.relative_to(root).as_posix() not in tree:
            raise ValueError("Geometry depth lacks exact original time or sealed asset")
    for track in clip.tracks:
        for observation in track.observations:
            if observation.mask.relative_to(root).as_posix() not in tree:
                raise ValueError("Geometry mask is outside the admitted tree")
    return clip, tracking_index(clip, root, tree)


def task_counts(rows):
    n = Counter(row["task"] for row in rows)
    return {task: n[task] for task in TASKS}


def draw(rows, arm):
    """Use the same per-source budget, task priority and duplicate rule."""
    order = {row["id"]: index for index, row in enumerate(rows)}
    eligible = [row for row in rows if row["task"] in DRAW_TASKS]

    def sort_key(row):
        tie = priority(row["id"])
        if arm == "G1":
            tie = order[row["id"]]
        view = row["metadata"].get("view", "fixed_30s") if arm == "G2" else ""
        return DRAW_TASKS[row["task"]], view != "fixed_30s", tie

    distinct = {}
    for row in sorted(eligible, key=sort_key):
        unit = row_key(row) if arm == "G2" else evidence(row)[1]
        distinct.setdefault(unit, row)
    return list(distinct.values())[:REVIEW_LIMIT]


def make_review(slot, clip, raw, rendered, sheets):
    mapping, prompt_cards = {}, []
    files = {view.name: (clip.video if view.name == "fixed_30s" else Path(view.media)) for view in rendered}
    membership = {}
    for arm, rows in raw.items():
        for row in draw(rows, arm):
            membership.setdefault(row["id"], {"row": row, "arms": []})["arms"].append(arm)
    for identifier, entry in sorted(membership.items(), key=lambda pair: priority(pair[0])):
        row, arms = entry["row"], entry["arms"]
        alias = f"Q-{priority(f'review|{identifier}')[:16]}"
        if alias in mapping:
            raise ValueError("Repeated anonymous review alias")
        view_name = row["metadata"].get("view", "fixed_30s")
        view = next(item for item in rendered if item.name == view_name)
        prompt_cards.append({
            "alias": alias, "task": row["task"], "question": row["question"],
            "image_sheets": sheets[view_name], "film": str(files[view_name]),
            "shown_frame_ids": [frame - view.start for frame in view.anchors],
            "shown_timestamps_s": [(frame - view.start) / 15 for frame in view.anchors],
            "query_frame_ids": row["metadata"]["frame_ids"],
            "query_timestamps_s": row["metadata"]["timestamps_s"],
        })
        mapping[alias] = {
            "id": identifier, "arms": arms, "expected_answer": row["answer"],
            "slot": slot, "view": view_name, "parent_key": row_key(row),
            "evidence_unit": None if "G2" in arms else evidence(row)[1],
        }
    return prompt_cards, mapping


def anonymous_result(slot, original, selected, generated, reviews, gates, checks, elapsed):
    population = {"G0": original, "G1": selected, "G2": generated}
    return {
        "slot": slot, "elapsed_seconds": round(elapsed, 3),
        "rows": {arm: task_counts(rows) for arm, rows in population.items()},
        "distinct_parent_keys": {arm: len({row_key(row) for row in rows}) for arm, rows in population.items()},
        "distinct_g0_proxy_units": len({evidence(row)[1] for row in original}),
        "G2_views": {view: task_counts([row for row in generated if row["metadata"]["view"] == view])
                     for view in gates},
        "G2_gates": gates,
        "verified_derivatives": checks,
        "review_rows": {arm: sum(arm in row["arms"] for row in reviews.values()) for arm in population},
        "unique_review_rows": len(reviews),
        "shared_G0_G1_review_rows": sum(set(row["arms"]) == {"G0", "G1"} for row in reviews.values()),
    }


def run(run_dir, attempt):
    if os.getenv("CUDA_VISIBLE_DEVICES") != "" or len(os.sched_getaffinity(0)) > 4:
        raise ValueError("Expected CPU-only execution with no more than four visible CPU cores")
    cv2.setNumThreads(1)
    run_dir = run_dir.resolve(strict=True)
    if run_dir.name != RUN_ID or Path(attempt).name != attempt or not attempt.startswith("attempt-"):
        raise ValueError("Expected the registered method run and a fresh attempt name")
    prior = run_dir.parent / PRIOR_ID
    geometry = run_dir.parent / GEOMETRY_ID / "geometry/attempt-03"
    verified_registration(run_dir, prior)
    destination = run_dir / "generation" / attempt
    destination.mkdir(parents=True)
    review = destination / "review"
    review.mkdir()

    start = monotonic()
    expected, sources = load_cohort(prior)
    encountered = []
    slots = []
    prompts = []
    private_keys = {}
    original_keys = {row_key(row) for row in expected}
    if len(original_keys) != len(expected):
        raise ValueError("Original r16 semantics are not unique")
    for video, source in sorted(sources.items(), key=lambda item: item[1]["slot"]):
        slot_clock = monotonic()
        slot = source["slot"]
        output = destination / f"slot-{slot:02d}"
        output.mkdir()
        clip, tracked = verify_cache(source)
        truth = [row for row in expected if row["video_path"] == video]
        samples = _run_teacher(clip, QAConfig(max_samples_per_task=dict.fromkeys(TASKS, STOCK_CAP)))
        replay = [row for task in TASKS for row in samples.records[task]]
        assert_equal(
            {row["id"]: canonical(row) for row in replay},
            {row["id"]: canonical(row) for row in truth}, "G0 teacher replay changed",
        )
        assert_equal(len(replay), len(truth), "G0 teacher count changed")
        encountered.extend(replay)
        diagnostics = geometry_rows(geometry / f"paired-slot-{slot:02d}.json", truth, slot)
        selected = select_cached(replay, diagnostics)
        print(f"Method slot {slot}: G0 replayed {len(replay)}, G1 retained {len(selected)}", flush=True)
        media_paths, rgb, sheets, checks = build_media(clip.video, output)
        rendered = views(video, [str(path) for path in media_paths])
        # Canonical-like rows use portable paths. The private review points to the files.
        portable_views = views(video, [path.relative_to(destination).as_posix() for path in media_paths])
        generated, gates = generate(clip, portable_views, rgb, tracked, original_keys)
        arms = {"G0": replay, "G1": selected, "G2": generated}
        cards, key = make_review(slot, clip, arms, rendered, sheets)
        if private_keys.keys() & key.keys():
            raise ValueError("Review aliases overlap across sources")
        slots.append(anonymous_result(slot, replay, selected, generated, key, gates, checks, monotonic() - slot_clock))
        prompts.extend(cards)
        private_keys.update(key)
        store_json(output / "rows.private.json", arms)
        store_json(review / f"slot-{slot:02d}-prompts.json", cards)
        store_json(output / "key.private.json", key)
        store_json(output / "aggregate.json", slots[-1])
        print(f"Method slot {slot}: G2 {task_counts(generated)}, {len(cards)} blind review cards", flush=True)

    actual = reservoir(encountered, STOCK_CAP)
    assert_equal(canonical(actual), canonical(expected), "G0 global selected canonical bytes or ordering changed")
    total_rows = {
        arm: {task: sum(slot["rows"][arm][task] for slot in slots) for task in TASKS}
        for arm in ("G0", "G1", "G2")
    }
    store_json(review / "prompts.json", sorted(prompts, key=lambda card: card["alias"]))
    store_json(destination / "review-key.private.json", private_keys)
    store_json(destination / "aggregate.json", {
        "source_completions": 5, "source_failures_with_unknown_yield": 1,
        "G0_seed": 0, "G0_per_task_cap": STOCK_CAP, "review_seed": 42, "review_budget_per_clip_arm": REVIEW_LIMIT,
        "G0_canonical_sha256": sha256(canonical(actual)).hexdigest(),
        "G0_byte_exact": True, "G1_source": "existing_r18_geometry_diagnostics_without_ratings",
        "rows": total_rows, "slots": slots,
        "G2_slots_with_new_candidates": sum(bool(sum(slot["rows"]["G2"].values())) for slot in slots),
        "no_formal_release": True, "B5_loader_unverified": True,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "pyav": av.__version__},
        "elapsed_seconds": round(monotonic() - start, 3),
    })
    print(f"G0 replay byte-identical across five sources. Aggregate counts: {total_rows}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt")
    args = parser.parse_args()
    run(args.run, args.attempt)
