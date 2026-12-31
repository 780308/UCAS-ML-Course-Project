"""Synthetic tests for the production candidate and blind audit library."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256

import av
import numpy as np
import pytest

import course_r17_production as production
from course_r16_counts import canonical, evidence
from spatial_pipeline.qa.config import TASKS, QAConfig
from spatial_pipeline.qa.dataset import file_sha256, read_json, write_json
from spatial_pipeline.qa.generate import generate


def synthetic_cache(root, *, tracks, pixel, many_tracks=False):
    root.mkdir()
    video = root / "video.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("mpeg4", rate=15)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        image = np.full((32, 32, 3), pixel, dtype=np.uint8)
        for index in range(450):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = index + 30
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))

    with av.open(str(video)) as container:
        timestamps = [frame.time for frame in container.decode(video=0)]
    assert len(timestamps) == 450

    metadata = {
        "schema_version": 1, "pipeline": "object_rgb_sam31",
        "geometry": {
            "camera_axes": "right/down/forward", "depth": "z-depth",
            "units": "model-estimated metres",
        },
        "frames": [], "observations": [], "objects": [],
    }
    np.save(root / "depth.npy", np.full((32, 32), 2, np.float32))
    frame_ids = range(0, 450, 15)
    for index in frame_ids:
        pose = np.eye(4)
        pose[2, 3] = index / 15 if tracks else 0
        metadata["frames"].append({
            "frame_id": index, "timestamp_s": timestamps[index], "depth_path": "depth.npy",
            "intrinsics": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            "T_world_from_camera": pose.tolist(),
        })
    if tracks:
        categories = ("person", "bench", "door", "tree", "car", "pole", "bike", "wall")
        for track_num, category in enumerate(categories if many_tracks else categories[:3]):
            mask = np.zeros((32, 32), dtype=bool)
            if many_tracks:
                y, x = divmod(track_num, 4)
                mask[y * 16:y * 16 + 16, x * 8:x * 8 + 8] = True
            else:
                mask[:10, track_num * 10:track_num * 10 + 9] = True
            mask_file = f"mask_{track_num}.npy"
            np.save(root / mask_file, mask)
            ids = []
            for index in frame_ids:
                ident = f"obs_{track_num}_{index}"
                ids.append(ident)
                if many_tracks:
                    angle = 2 * np.pi * track_num / len(categories)
                    position = [2 * np.cos(angle), 0, 5 + 2 * np.sin(angle)]
                else:
                    position = ([index / 15, 0, 0], [0, 0, 4], [2, 0, 2])[track_num]
                metadata["observations"].append({
                    "observation_id": ident, "frame_id": index,
                    "position_world": position, "mask_path": mask_file,
                })
            metadata["objects"].append({
                "object_id": f"sam31_{track_num}", "semantic_concept": category,
                "observation_ids": ids,
            })
    write_json(root / "metadata.json", metadata)
    return {path.name: file_sha256(path) for path in root.iterdir()}


def authenticated(slot, root, tree):
    return {"slot": slot, "status": "authenticated", "root": root, "tree": tree}


def test_native_teacher_full_replay_and_zero_distinct_from_failure(tmp_path, monkeypatch):
    live, zero = tmp_path / "live", tmp_path / "zero"
    live_tree = synthetic_cache(live, tracks=True, pixel=32)
    zero_tree = synthetic_cache(zero, tracks=False, pixel=48)
    config = QAConfig(max_samples_per_task=dict.fromkeys(TASKS, 1))
    actual_caps = []
    run_teacher = production._run_teacher

    def traced(clip, settings):
        actual_caps.append(settings.max_samples_per_task)
        return run_teacher(clip, settings)

    monkeypatch.setattr(production, "_run_teacher", traced)
    report = production.generate_m0([
        authenticated(6, live, live_tree),
        authenticated(7, zero, zero_tree),
        authenticated(8, zero, zero_tree | {"metadata.json": "0" * 64}),
        {"slot": 9, "status": "unstarted", "reason": "clock"},
        {"slot": 10, "status": "pending"},
    ], config)
    live_result, zero_result, failed, unstarted, pending = report["slots"]
    assert [slot["status"] for slot in report["slots"]] == [
        "completed", "zero", "failed", "unstarted", "pending",
    ]
    assert zero_result["native_valid_total"] == 0
    assert zero_result["cap_per_task"] == 1
    assert zero_result["native"]["T4"]["rejection_reasons"] == {"insufficient_camera_travel": 1}
    assert failed["native"] is unstarted["native"] is pending["native"] is None
    assert failed["error_type"] == "ValueError"
    assert "authenticated tree" in failed["reason"]
    assert unstarted["reason"] == "clock"
    total = live_result["native_valid_total"]
    assert total == len(report["raw"]) > 100
    assert actual_caps == [
        dict.fromkeys(TASKS, value) for value in (0, total, 0, 1)
    ]

    reference_output = tmp_path / "teacher"
    native = generate(
        [(live / "metadata.json", live / "video.mp4")], reference_output,
        QAConfig(max_samples_per_task=dict.fromkeys(TASKS, total)),
    )
    assert live_result["native"] == native
    assert report["raw"] == read_json(reference_output / "qa_pairs.json")
    assert all(native[task]["valid"] == native[task]["selected"] > 0 for task in TASKS)
    assert set(report["candidate_slots"].values()) == {6}
    assert len(report["candidates"]) + len(report["duplicates"]) + len(report["quarantine"]) == total


def test_replay_pass_disagreement_and_duplicate_sources_fail_closed(tmp_path, monkeypatch):
    root = tmp_path / "zero"
    tree = synthetic_cache(root, tracks=False, pixel=10)
    first = authenticated(1, root, tree)
    second = authenticated(2, root, tree)
    report = production.generate_m0([first, second])
    assert [row["status"] for row in report["slots"]] == ["zero", "failed"]
    assert "already admitted" in report["slots"][1]["reason"]

    run_teacher = production._run_teacher

    def changed(clip, config):
        result = run_teacher(clip, config)
        if config.max_samples_per_task["T1"] > 0:
            result.rejections["T1"]["synthetic_drift"] += 1
        return result

    monkeypatch.setattr(production, "_run_teacher", changed)
    report = production.generate_m0([first])
    assert report["slots"][0]["status"] == "failed"
    assert "Teacher counts changed" in report["slots"][0]["reason"]
    assert report["raw"] == report["candidates"] == []


def row(ident, *, task="T1", slot=1, question=None, answer=None, frames=None, roles=None):
    default_roles = {"T1": ["a", "b"], "T2": ["a", "b", "c"], "T3": ["a"], "T4": []}
    answers = {"T1": "1.0", "T2": "front-left", "T3": "right", "T4": "straight"}
    if frames is None:
        frames = [0, 15, 30, 45] if task in ("T3", "T4") else [0]
    return {
        "id": ident, "task": task, "video_path": f"videos/slot{slot}.mp4",
        "question": f"Question {ident}" if question is None else question,
        "answer": answers[task] if answer is None else answer,
        "answer_type": "numeric" if task == "T1" else "categorical",
        "metadata": {"frame_ids": frames, "object_ids": default_roles[task] if roles is None else roles},
    }


def test_cleaning_keeps_frozen_first_and_quarantines_all_conflict_members():
    first = row("z-first", question="  Ｈow    far? ")
    duplicate = row("a-later", question="how far?", roles=["b", "a"])
    cross_source = row("same-text", slot=2, question=" How far? ")
    answer_a = row("answer-a", question="Answer conflict")
    answer_b = row("answer-b", question="ANSWER CONFLICT", answer="2.0")
    role_a = row("role-a", task="T2", question="Ordered roles")
    role_b = row("role-b", task="T2", question="ordered roles", roles=["b", "a", "c"])
    id_a = row("repeated-id", question="one")
    id_b = row("repeated-id", slot=2, question="two")
    records = [first, duplicate, cross_source, answer_a, answer_b, role_a, role_b, id_a, id_b, first]
    slots = [1, 1, 2, 1, 1, 1, 1, 1, 2, 1]
    entries = list(zip(slots, records, strict=True))
    before = deepcopy(entries)
    cleaned = production.clean_m0(entries)
    assert entries == before
    assert cleaned["candidates"] == [first, cross_source]
    assert cleaned["candidate_slots"] == {"z-first": 1, "same-text": 2}
    assert [(item["ordinal"], item["kept_id"]) for item in cleaned["duplicates"]] == [
        (2, "z-first"), (10, "z-first"),
    ]
    assert [(item["ordinal"], item["reasons"]) for item in cleaned["quarantine"]] == [
        (4, ["answer_conflict"]), (5, ["answer_conflict"]),
        (6, ["role_conflict"]), (7, ["role_conflict"]),
        (8, ["id_conflict"]), (9, ["id_conflict"]),
    ]


def screen(row, grade=None, *, group="1"):
    timed, unit, _ = evidence(row)
    return {
        "id": row["id"], "clip": row["video_path"], "group": group, "unit": unit,
        "task": row["task"], "timed": timed,
        "grade": grade if grade is not None else ("pass" if timed else "outside"),
    }


def batch(entries, slots):
    clean = production.clean_m0(entries)
    states = []
    for slot in slots:
        rows = [row for number, row in entries if number == slot]
        counts = Counter(row["task"] for row in rows)
        states.append({
            "slot": slot, "status": "completed" if rows else "pending",
            "native": {task: {"valid": counts[task]} for task in TASKS} if rows else None,
            "tasks": {
                task: {"raw": counts[task], "candidates": counts[task],
                       "duplicates": 0, "quarantined": 0}
                for task in TASKS
            },
        })
    return clean | {"slots": states}


def test_frozen_review_uses_only_structure_and_covers_every_parent():
    slots = [6, 7, 8, 9, 10]
    entries, structural = [], []
    for slot in slots[:-1]:
        for index in range(5):
            ident = f"static-{slot}-{index}"
            frames = [30] if index == 4 else [0]
            targets = ["a", f"b{index}"]
            item = row(ident, slot=slot, frames=frames, roles=targets)
            entries.append((slot, item))
            grade = "risk" if index < 4 else "outside"
            structural.append(screen(item, grade))

        for index in range(4):
            item = row(f"relative-{slot}-{index}", task="T2", slot=slot, roles=["a", "b", f"c{index}"])
            entries.append((slot, item))
            structural.append(screen(item, group=str(index)))

        item = row(f"camera-{slot}", task="T4", slot=slot)
        entries.append((slot, item))
        structural.append(screen(item))

    sibling = row("same-operational-unit", slot=6, frames=[1], roles=["b0", "a"])
    entries.append((6, sibling))
    structural.append(screen(sibling, "unknown"))
    source = batch(entries, slots)
    plan = production.freeze_plans(source, structural)
    scrubbed = deepcopy(source)
    for item in scrubbed["candidates"]:
        del item["answer"]
        del item["question"]
    assert production.freeze_plans(scrubbed, list(reversed(structural))) == plan
    assert plan["sha256"] == production.sha256(canonical(
        {key: value for key, value in plan.items() if key != "sha256"}
    )).hexdigest()

    assert plan["slots"] == slots
    for round_rows in plan["audit"]["rounds"]:
        assert [item["task"] for item in round_rows] == ["T1", "T2", "T4"]
    assert [item["task"] for item in plan["audit"]["risk"]] == ["T1"]
    assert plan["audit"]["risk"][0]["grade"] in ("B", "C")
    audited = [item for group in plan["audit"]["rounds"] for item in group] + plan["audit"]["risk"]
    assert len({item["unit"] for item in audited}) == len(audited)
    assert plan["audit"]["tasks"]["T3"] == {
        "units": 0, "empty": True, "random_deficit": 2,
        "eligible_risk_after_random": 0, "risk_deficit": 1,
    }
    assert len(plan["strata"]) == 20
    assert all(row["empty"] and row["native_valid"] is None for row in plan["strata"][-4:])
    assert plan["totals"]["grades"] == {"A": 20, "B": 17, "C": 4}
    assert plan["totals"]["unit_reused_rows"] == 1
    assert plan["totals"]["semantic_reused_rows"] == 17
    assert len(plan["representatives"]) == len(entries) - 1
    same_unit = structural[-1]["unit"]
    rep = next(item for item in plan["representatives"] if item["unit"] == same_unit)
    assert rep["id"] == min(
        ["static-6-0", "same-operational-unit"],
        key=lambda ident: production._priority("representative", ident),
    )

    packs = plan["extra_packs"]
    extras = [item for pack in packs for item in pack]
    assert all(1 <= len(pack) <= 8 for pack in packs)
    assert all(len(pack) == 8 for pack in packs[:-1])
    assert [item["grade"] for item in extras] == sorted(item["grade"] for item in extras)
    assert {item["id"] for item in extras}.isdisjoint(item["id"] for item in audited)
    assert Counter(item["id"] for item in extras + audited) == Counter(item["id"] for _, item in entries)
    assert [item["task"] for item in extras[:4]] == ["T2", "T4", "T2", "T4"]


def test_empty_batch_and_screen_contradictions():
    result = production.generate_m0([
        {"slot": 61, "status": "failed", "reason": "operator"},
        {"slot": 62, "status": "unstarted"},
    ])
    plan = production.freeze_plans(result, [])
    assert plan["representatives"] == plan["audit"]["risk"] == plan["extra_packs"] == []
    assert plan["audit"]["rounds"] == [[], []]
    assert len(plan["strata"]) == 8
    assert all(item["native_valid"] is None for item in plan["strata"])
    assert {item["status"] for item in plan["strata"]} == {"failed", "unstarted"}
    assert plan["totals"]["grades"] == dict.fromkeys(production.GRADES, 0)

    item = row("only-parent")
    result = batch([(1, item)], [1])
    with pytest.raises(ValueError, match="requires exactly one"):
        production.freeze_plans(result, [])
    with pytest.raises(ValueError, match="disagrees"):
        production.freeze_plans(result, [screen(item) | {"unit": "wrong"}])
    repeated_source = row("same-source-other-slot")
    with pytest.raises(ValueError, match="one-to-one"):
        production.freeze_plans(
            batch([(1, item), (2, repeated_source)], [1, 2]),
            [screen(item), screen(repeated_source)],
        )
    with pytest.raises(ValueError, match="Invalid production input status"):
        production.generate_m0([{"slot": 1, "status": "zero"}])
    with pytest.raises(ValueError, match="frozen order"):
        production.generate_m0([{"slot": key, "status": "pending"} for key in (2, 1)])


def registry(*known_digests):
    return [
        {
            "slot": slot,
            "video_sha256": (
                known_digests[slot - 1] if slot <= len(known_digests)
                else sha256(f"synthetic registry entry {slot}".encode()).hexdigest()
            ),
        }
        for slot in range(1, 63)
    ]


def worker_position(slot, clip_root, tree, export):
    settings = QAConfig(max_samples_per_task=dict.fromkeys(TASKS, 2000))
    counts = generate([(clip_root / "metadata.json", clip_root / "video.mp4")], export, settings)
    selected = read_json(export / "qa_pairs.json")
    return authenticated(slot, clip_root, tree) | {
        "native": counts, "stock_selected_sha256": sha256(canonical(selected)).hexdigest(),
    }


def test_registered_replay_verifies_real_teacher_stock_and_preserves_outcomes(tmp_path):
    live, zero = tmp_path / "live", tmp_path / "zero"
    live_tree = synthetic_cache(live, tracks=True, pixel=32)
    zero_tree = synthetic_cache(zero, tracks=False, pixel=48)
    book = registry(live_tree["video.mp4"], zero_tree["video.mp4"])
    active = worker_position(1, live, live_tree, tmp_path / "stock-live")
    empty = worker_position(2, zero, zero_tree, tmp_path / "stock-zero")
    other = [
        {"slot": 3, "status": "excluded", "reason": "synthetic policy"},
        {"slot": 4, "status": "failed", "reason": "synthetic worker failure"},
        {"slot": 5, "status": "unstarted", "reason": "synthetic cutoff"},
    ]
    report = production.checked_replay(book, [active, empty, *other])
    assert [state["status"] for state in report["slots"]] == [
        "completed", "zero", "excluded", "failed", "unstarted",
    ]
    assert report["slots"][0]["stock"]["selected_sha256"] == active["stock_selected_sha256"]
    assert report["slots"][0]["stock"]["native"] == active["native"]
    assert report["slots"][0]["native"]["T3"]["valid"] == 147
    assert report["slots"][0]["stock"]["native"]["T3"]["selected"] == 147
    assert report["slots"][1]["stock"]["selected_sha256"] == sha256(canonical([])).hexdigest()

    screened = [screen(item) for item in report["candidates"]]
    plan = production.checked_batch(book, report, screened)
    assert plan["registry_sha256"] == report["registry_sha256"]
    assert plan["sha256"] == sha256(canonical({k: v for k, v in plan.items() if k != "sha256"})).hexdigest()
    assert plan["totals"]["candidate_rows"] == len(report["candidates"])
    assert [entry["status"] for entry in plan["strata"][::4]] == [
        "completed", "zero", "excluded", "failed", "unstarted",
    ]
    assert plan["strata"][4]["native_valid"] == 0
    assert plan["strata"][8]["native_valid"] is None

    tampered = deepcopy(report)
    ident = tampered["candidates"][0]["id"]
    tampered["candidate_slots"][ident] = 2
    with pytest.raises(ValueError, match="wrong registered slot"):
        production.checked_batch(book, tampered, screened)

    wrong_counts = deepcopy(active)
    wrong_counts["native"]["T3"]["valid"] += 1
    wrong_inputs = [
        (wrong_counts, "task counts"),
        (active | {"stock_selected_sha256": "0" * 64}, "stock teacher reservoir"),
        (empty | {"slot": 1}, "registered slot"),
    ]
    for bad_position, message in wrong_inputs:
        bad = production.checked_replay(book, [bad_position, empty, *other])
        assert bad["slots"][0]["status"] == "failed"
        assert message in bad["slots"][0]["reason"]
        assert bad["raw"] == bad["candidates"] == []


def test_stock_worker_reservoir_matches_native_above_2000(tmp_path):
    root = tmp_path / "dense"
    tree = synthetic_cache(root, tracks=True, pixel=72, many_tracks=True)
    book = registry(tree["video.mp4"])
    active = worker_position(1, root, tree, tmp_path / "stock")
    positions = [active, *[{"slot": slot, "status": "pending"} for slot in range(2, 6)]]
    report = production.checked_replay(book, positions)
    replay = report["slots"][0]
    assert replay["status"] == "completed", replay.get("reason")
    assert replay["native"]["T2"]["valid"] == active["native"]["T2"]["valid"] > 2000
    assert replay["native"]["T2"]["selected"] == replay["native"]["T2"]["valid"]
    assert replay["stock"]["native"]["T2"]["selected"] == 2000
    assert replay["stock"]["selected_sha256"] == active["stock_selected_sha256"]


def test_registered_boundaries_pending_lock_and_stock_config():
    book = registry()
    pending = [{"slot": slot, "status": "pending"} for slot in (61, 62)]
    result = production.checked_replay(book, pending)
    with pytest.raises(ValueError, match="resolved status"):
        production.checked_batch(book, result, [])

    excluded = [position | {"status": "excluded"} for position in pending]
    result = production.checked_replay(book, excluded)
    plan = production.checked_batch(book, result, [])
    assert plan["slots"] == [61, 62]
    assert {entry["status"] for entry in plan["strata"]} == {"excluded"}
    assert len(plan["strata"]) == 8

    with pytest.raises(ValueError, match="same pinned production registry"):
        production.checked_batch(registry("0" * 64), result, [])
    with pytest.raises(ValueError, match="complete registered batch"):
        production.checked_replay(book, [{"slot": slot, "status": "pending"} for slot in (1, 6)])
    with pytest.raises(ValueError, match="complete registered batch"):
        production.checked_replay(book, excluded[:1])
    with pytest.raises(ValueError, match="stock teacher QA config"):
        production.checked_replay(book, pending, QAConfig(min_motion_displacement_m=0.01))
