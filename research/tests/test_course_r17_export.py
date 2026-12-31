from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

import course_r17_export as export
from course_r16_counts import canonical, evidence
from course_r17_production import clean_m0
from spatial_pipeline.qa.dataset import file_sha256
from spatial_pipeline.qa.templates import QUESTIONS


def qa(task, label, *, video=None, frames=None, targets=None):
    times = {
        "T1": [0], "T2": [0], "T3": [0, 15, 30, 45, 60, 75], "T4": [0, 15, 30],
    }
    default_targets = {"T1": ["a", "b"], "T2": ["a", "b", "c"], "T3": ["a"], "T4": []}
    answers = {"T1": "1.50", "T2": "front-left", "T3": "forward", "T4": "straight"}
    frames = times[task] if frames is None else frames
    targets = default_targets[task] if targets is None else targets
    return {
        "id": label, "task": task, "video_path": video or "videos/" + "a" * 64 + ".mp4",
        "question": QUESTIONS[task].format(
            a=label + " sign", b="lamp", c="tree", time=frames[0] / 15,
            start=frames[0] / 15, end=frames[-1] / 15,
        ),
        "answer": answers[task], "answer_type": "numeric" if task == "T1" else "categorical",
        "metadata": {
            "frame_ids": frames, "object_ids": targets, "timestamps_s": [index / 15 for index in frames],
            "proof": {"measurement": [1, 2, 3]},
        },
    }


def prepared(rows, slots=None, groups=None):
    slots = slots or dict.fromkeys((row["id"] for row in rows), 1)
    groups = groups or {row["id"]: row["id"] for row in rows}
    structural = []
    for row in rows:
        timed, unit, _ = evidence(row)
        structural.append({
            "id": row["id"], "clip": row["video_path"], "task": row["task"], "unit": unit,
            "group": groups[row["id"]], "timed": timed, "grade": "pass" if timed else "outside",
        })
    return {"candidates": rows, "candidate_slots": slots, "raw": rows, "quarantine": []}, structural


def read(path):
    return json.loads(path.read_bytes())


def approval(parent, repair):
    return export.RepairApproval(
        parent["id"], repair.row["id"], sha256(canonical(parent)).hexdigest(),
        sha256(canonical(repair.row)).hexdigest(), "Inapplicable: ambiguous referent",
        parent["answer"], True, True, "a" * 64,
    )


@pytest.mark.parametrize("attribute", ["right", "leftmost", "to the rear", "back-left", "2m", "45", "red forward"])
def test_answer_and_position_cues_are_rejected(attribute):
    with pytest.raises(ValueError, match="literal attribute"):
        export.make_repair(qa("T3", "sample"), "W2", role="a", attribute=attribute)


def build(rows, ratings=None, **kwargs):
    return export.build_inventory(
        *prepared(rows), rows, ratings if ratings is not None else dict.fromkeys((r["id"] for r in rows), "K"),
        **kwargs,
    )


def video(path, *, color="red", frames=450):
    ffmpeg = Path(sys.executable).parent / "ffmpeg"
    subprocess.run([
        str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s=1280x720:r=15", "-frames:v", str(frames),
        "-c:v", "libx264", "-preset", "ultrafast", "-threads", "1", "-video_track_timescale", "15360",
        str(path),
    ], check=True, timeout=30)
    return f"videos/{file_sha256(path)}.mp4"


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    folder = tmp_path_factory.mktemp("clips")
    first, second = folder / "first.mp4", folder / "second.mp4"
    return {video(first): first, video(second, color="blue"): second}


def test_repairs_keep_original_identity_options_and_exact_w1_time():
    parent = qa("T3", "teacher")
    original = deepcopy(parent)
    first = export.make_repair(parent, "W1")
    child = first.row
    assert child["question"] == parent["question"].replace(" sign move", " sign (shown at 4.27 seconds) move")
    assert child["id"].startswith(parent["id"] + "-w1-")
    assert export.make_repair(parent, "W1") == first
    assert child | {"id": parent["id"], "question": parent["question"]} == original
    child["metadata"]["proof"]["measurement"].append(4)
    assert parent == original
    second = export.make_repair(parent, "W2", role="a", attribute="red striped")
    assert second.row["question"] == parent["question"].replace("teacher sign", "red striped teacher sign")
    assert second.row["id"] != child["id"]
    long_interval = qa("T3", "too long", frames=list(range(15, 180, 15)))
    with pytest.raises(ValueError, match="Invalid motion window"):
        export.make_repair(long_interval, "W1")
    with pytest.raises(ValueError, match="in-window"):
        export.make_repair(qa("T3", "outside", frames=[15, 30]), "W1")
    with pytest.raises(ValueError, match="requires an unmodified T3"):
        export.make_repair(qa("T4", "path"), "W1")
    with pytest.raises(ValueError, match="literal attribute"):
        export.make_repair(parent, "W2", role="b", attribute="red")


def test_w2_addresses_original_order_and_rejects_ambiguous_roles():
    parent = qa("T2", "teacher")
    repaired = export.make_repair(parent, "W2", role="b", attribute="striped red")
    assert repaired.row["question"] == parent["question"].replace("the lamp,", "the striped red lamp,")
    assert repaired.row["metadata"]["object_ids"] == ["a", "b", "c"]
    ambiguous = parent | {
        "question": parent["question"].replace("the teacher sign", "the painted stand and face the placard"),
    }
    with pytest.raises(ValueError, match="Ambiguous role boundaries"):
        export.make_repair(ambiguous, "W2", role="b", attribute="striped red")


@pytest.mark.parametrize("field,value", [
    ("answer", "left"), ("task", "T4"), ("video_path", "videos/" + "b" * 64 + ".mp4"),
    ("id", "forged"), ("question", "Did it turn left?"), ("answer_type", "numeric"),
    ("metadata", {"object_ids": ["forged"], "frame_ids": [0, 15]}),
])
def test_repair_rejects_incorrect_lineage_or_mutation(field, value):
    parent = qa("T3", "teacher")
    repair = export.make_repair(parent, "W1")
    forged = replace(repair, row=repair.row | {field: value})
    with pytest.raises(ValueError, match="Repair differs"):
        build([parent], repairs=[forged])


def test_inventory_keeps_parent_grades_and_single_variant():
    parent = qa("T3", "teacher", frames=[15, 30, 45, 60, 75])
    production, facts = prepared([parent])
    repair = export.make_repair(parent, "W1")
    reviewed = [parent, repair.row]
    ratings = {parent["id"]: "X", repair.row["id"]: "K"}
    proof = approval(parent, repair)
    assert not export.build_inventory(production, facts, reviewed, ratings, repairs=[repair]).strict
    for rating in ("P", "U", "C"):
        assert not export.build_inventory(
            production, facts, reviewed, ratings | {parent["id"]: rating},
            repairs=[repair], approvals=[proof],
        ).strict
    for modified in (replace(proof, only_wording=False), replace(proof, unchanged_answer="left"),
                     replace(proof, child_digest="0"*64), replace(proof, reviewed_before_issue=False)):
        with pytest.raises(ValueError, match="approval"):
            export.build_inventory(production, facts, reviewed, ratings, repairs=[repair], approvals=[modified])
    inventory = export.build_inventory(production, facts, reviewed, ratings, repairs=[repair], approvals=[proof])
    original, child = inventory.entries
    assert original.grade == child.grade == "C"
    assert original.rating == "X" and child.rating == "K"
    assert child.parent == original.ident and inventory.strict == (child,)

    original_supported = export.build_inventory(
        production, facts, reviewed, ratings | {parent["id"]: "K"}, repairs=[repair],
    )
    assert [entry.ident for entry in original_supported.strict] == [parent["id"]]
    assert original_supported.entries[1].disposition == "parent_already_strict"
    held = export.build_inventory(
        production, facts, reviewed, ratings, repairs=[repair], withheld_groups=[(1, "T3", "teacher")],
    )
    assert not held.strict
    assert [entry.disposition for entry in held.entries] == ["withheld", "withheld"]
    with pytest.raises(ValueError, match="One versioned repair"):
        export.build_inventory(production, facts, reviewed, ratings, repairs=[repair, repair])
    with pytest.raises(ValueError, match="One versioned repair"):
        build([parent], repairs=[replace(repair, parent_id="missing")])


def test_ratings_reject_stale_review_bytes_and_adversarial_membership():
    row = qa("T1", "teacher")
    production, facts = prepared([row])
    with pytest.raises(ValueError, match="Reviewed bytes differ"):
        export.build_inventory(production, facts, [row | {"answer": "2.25"}], {"teacher": "K"})
    with pytest.raises(ValueError, match="correspond exactly"):
        export.build_inventory(production, facts, [], {"teacher": "K"})
    with pytest.raises(ValueError, match="correspond exactly"):
        export.build_inventory(production, facts, [row], {"teacher": True})
    with pytest.raises(ValueError, match="Repeated canonical"):
        export.build_inventory(production, facts, [row, row], {"teacher": "K"})
    with pytest.raises(ValueError, match="evidence unit"):
        export.build_inventory(production, [facts[0] | {"unit": "arbitrary"}], [row], {"teacher": "K"})
    with pytest.raises(ValueError, match="invalid production video"):
        build([row | {"video_path": "videos/other.mp4"}])
    assert not export.build_inventory(production, facts, [], {}).strict


def test_conflicting_repair_holds_connected_groups():
    parent = qa("T3", "same")
    repair = export.make_repair(parent, "W2", role="a", attribute="red")
    peer = qa("T3", "red same", targets=["other"])
    related = qa("T3", "related")
    control = qa("T1", "control")
    rows = [parent, peer, related, control]
    production, facts = prepared(rows, groups={
        parent["id"]: "one", peer["id"]: "two", related["id"]: "two", control["id"]: "three",
    })
    selected = rows + [repair.row]
    inventory = export.build_inventory(
        production, facts, selected, dict.fromkeys((row["id"] for row in selected), "K"), repairs=[repair],
    )
    assert [(entry.ident, entry.disposition) for entry in inventory.entries] == [
        (parent["id"], "conflicting_group"), (peer["id"], "question_conflict"),
        (related["id"], "conflicting_group"), (control["id"], "strict"),
        (repair.row["id"], "question_conflict"),
    ]


def test_repair_matching_normalized_quarantine_withholds_both_parent_components():
    parent = qa("T3", "teacher")
    parent_peer = qa("T3", "teacher-peer")
    linked = qa("T3", "linked", frames=[120, 135, 150, 165, 180], targets=["linked"])
    later = qa("T3", "later", frames=[270, 285, 300, 315, 330], targets=["linked"])
    repair = export.make_repair(parent, "W1")
    raw_one = qa("T3", "raw-a", targets=["linked"]) | {"question": repair.row["question"].upper()}
    raw_two = qa("T3", "raw-b", targets=["other"]) | {"question": "  " + repair.row["question"] + "  "}
    bridge = qa("T3", "raw-bridge", frames=[60, 75, 90, 105, 120], targets=["linked"])
    raw = [parent, parent_peer, linked, later, raw_one, raw_two, bridge, bridge | {"answer": "left"}]
    production = clean_m0((1, row) for row in raw) | {"raw": raw}
    rows = production["candidates"]
    _, facts = prepared(rows, groups={"teacher": "g1", "teacher-peer": "g1", "linked": "g2", "later": "g3"})
    reviewed = rows + [repair.row]
    inventory = export.build_inventory(
        production, facts, reviewed, dict.fromkeys((row["id"] for row in reviewed), "K"), repairs=[repair],
    )
    assert [entry.ident for entry in inventory.strict] == ["later"]
    assert [entry.disposition for entry in inventory.entries] == [
        "raw_quarantine_group", "raw_quarantine_group", "raw_quarantine_group", "strict",
        "raw_quarantine_collision",
    ]
    entry = inventory.entries[-1]
    assert entry.summary()["raw_quarantine_ordinals"] == [5, 6]
    assert entry.rating == "K"


def test_repair_matching_quarantined_id_across_sources(tmp_path):
    parent = qa("T3", "teacher")
    repair = export.make_repair(parent, "W2", role="a", attribute="striped red")
    second = "videos/" + "b" * 64 + ".mp4"
    linked = qa("T2", "linked", video=second)
    other = qa("T2", "another", video=second) | {"id": repair.row["id"]}
    entries = [(1, parent), (2, linked), (2, other), (2, other | {"answer": "back-left"})]
    production = clean_m0(entries) | {"raw": [row for _, row in entries]}
    _, facts = prepared([parent, linked], slots={"teacher": 1, "linked": 2})
    reviewed = [parent, linked, repair.row]
    ratings = dict.fromkeys((row["id"] for row in reviewed), "K")
    inventory = export.build_inventory(production, facts, reviewed, ratings, repairs=[repair])
    assert not inventory.strict
    assert inventory.entries[-1].raw_quarantine_ordinals == (3, 4)
    output = tmp_path / "r17-development-pilot-empty"
    result = export.export_pilot(output, inventory, [], {})
    assert result["dispositions"] == {"raw_quarantine_group": 2, "raw_quarantine_collision": 1}
    assert {path.name for path in output.iterdir()} == {"inventory.json"}

    with pytest.raises(ValueError, match="incomplete or differs"):
        export.build_inventory(production | {"quarantine": []}, facts, reviewed, ratings, repairs=[repair])
    stale = [production["quarantine"][0] | {"ordinal": 2}, production["quarantine"][1]]
    with pytest.raises(ValueError, match="receipt differs"):
        export.build_inventory(production | {"quarantine": stale}, facts, reviewed, ratings, repairs=[repair])
    with pytest.raises(ValueError, match="requires the checked raw rows"):
        export.build_inventory({k: v for k, v in production.items() if k != "raw"}, facts, reviewed, ratings, repairs=[repair])


def test_pilot_reproducibly_rotates_source_and_task_and_preserves_units():
    rows, slots = [], {}
    for slot, digest in [(1, "a"), (2, "b"), (3, "c")]:
        for task in export.TASKS:
            for member in range(3):
                label = f"{slot}-{task}-{member}"
                targets = ["a", str(member % 2)] if task == "T1" else None
                row = qa(task, label, video=f"videos/{digest * 64}.mp4", targets=targets)
                rows.append(row)
                slots[label] = slot
    production, facts = prepared(rows, slots)
    ratings = dict.fromkeys(slots, "K")
    inventory = export.build_inventory(production, facts, rows, ratings)
    ids = export.select_pilot(inventory, limit=99)
    selected = {entry.ident: entry for entry in inventory.strict}
    assert len({selected[ident].unit for ident in ids}) == len(ids) == 15
    assert [(selected[ident].task, selected[ident].slot) for ident in ids[:8]] == [
        ("T1", 1), ("T2", 2), ("T3", 3), ("T4", 1),
        ("T1", 2), ("T2", 3), ("T3", 1), ("T4", 2),
    ]
    reordered = export.build_inventory(production, list(reversed(facts)), list(reversed(rows)), ratings)
    assert export.select_pilot(reordered, limit=5) == ids[:5]
    with pytest.raises(ValueError, match="below 1,000"):
        export.select_pilot(inventory, limit=1000)


def test_real_teacher_export_roundtrip(tmp_path, media):
    one, two = media
    original_rows = [qa("T3", "motion", video=one), qa("T2", "direction", video=two), qa("T1", "range", video=one)]
    production, facts = prepared(original_rows, {"motion": 1, "direction": 2, "range": 1})
    repair = export.make_repair(original_rows[0], "W1")
    selected = original_rows + [repair.row]
    ratings = {"motion": "X", "direction": "K", "range": "K", repair.row["id"]: "K"}
    inventory = export.build_inventory(
        production, facts, selected, ratings, repairs=[repair], approvals=[approval(original_rows[0], repair)],
    )
    before = canonical(original_rows)
    source_bytes = {path: path.read_bytes() for path in media.values()}
    ids = export.select_pilot(inventory, limit=3)
    assert ids == ["range", "direction", repair.row["id"]]

    output = tmp_path / "r17-development-pilot"
    result = export.export_pilot(output, inventory, ids, media)
    assert output.stat().st_mode & 0o777 == 0o700
    assert result == read(output / "inventory.json")
    assert read(output / "ids.json") == ids
    assert [record["id"] for record in read(output / "canonical.json")] == ids
    manifest = read(output / "dataset/manifest.json")
    assert manifest["selected_qa_ids"] == ids
    assert manifest["samples"] == 3 and manifest["unique_videos"] == 2
    assert manifest["sources"][0]["canonical_sha256"] == file_sha256(output / "canonical.json")
    verification = read(output / "verification.json")
    assert verification["loader"] == "unverified"
    assert "Preflight OK: 3 examples" in verification["preflight_stdout"]
    for relative, path in media.items():
        assert (output / "dataset" / relative).read_bytes() == source_bytes[path] == path.read_bytes()
        assert verification["media"][relative]["decoded_frames"] == 450
    assert canonical(original_rows) == before

    for path in output.rglob("*"):
        assert path.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        export.export_pilot(output, inventory, ids, media)
    assert result == read(output / "inventory.json")


def test_empty_writes_only_explicit_inventory(tmp_path, monkeypatch):
    row = qa("T1", "unreviewed")
    inventory = build([row], {row["id"]: "P"})
    monkeypatch.setattr(export, "_run", lambda *_: pytest.fail("An empty inventory must not run teacher tools"))
    output = tmp_path / "r17-development-pilot-empty"
    record = export.export_pilot(output, inventory, export.select_pilot(inventory, limit=5), {})
    assert {path.name for path in output.iterdir()} == {"inventory.json"}
    assert record["status"] == "empty_strict_inventory"
    assert record["parent_grades"] == {"A": 1, "B": 0, "C": 0}
    assert record["graded_inventory"][0]["strict_rating"] == "P"


@pytest.mark.parametrize("name", [
    "train_1000", "full-size", "pilot", "r17-development-pilot-train-1000", "r17-development-pilot-formal",
    "r17-development-pilot-full-size", "r17-development-pilot-train1000",
])
def test_development_export_rejects_ambiguous_or_formal_names(tmp_path, name):
    target = tmp_path / name
    with pytest.raises(ValueError, match="Use the r17-development-pilot directory name"):
        export.export_pilot(target, build([]), [], {})
    assert not target.exists()


def test_pack_rejects_stale_media_indirect_paths_and_wrong_selection(tmp_path, media):
    first, second = media
    row = qa("T3", "motion", video=first)
    inventory = build([row])
    nonprivate = tmp_path / "nonprivate"
    nonprivate.mkdir(mode=0o700)
    nonprivate.chmod(0o755)
    with pytest.raises(ValueError, match="private directory"):
        export.export_pilot(nonprivate / "r17-development-pilot", inventory, [row["id"]], media)
    destination = tmp_path / "r17-development-pilot-blocked"
    with pytest.raises(ValueError, match="strict pilot order"):
        export.export_pilot(destination, inventory, ["motion", "motion"], media)
    with pytest.raises(ValueError, match="strict pilot order"):
        export.export_pilot(destination, inventory, [], media)
    with pytest.raises(ValueError, match="authenticated digest"):
        export.export_pilot(destination, inventory, [row["id"]], {first: media[second]})
    link = tmp_path / "link.mp4"
    link.symlink_to(media[first])
    with pytest.raises(ValueError, match="direct regular"):
        export.export_pilot(destination, inventory, [row["id"]], {first: link})
    assert not destination.exists()
    assert not list(tmp_path.glob(".r17-development-*"))


@pytest.mark.parametrize("failure", ["not_video", "wrong_clock"])
def test_fully_decodes_media_and_rejects_bad_video(tmp_path, failure):
    path = tmp_path / "invalid.mp4"
    if failure == "not_video":
        path.write_bytes(b"not video" * 1000)
        relative = f"videos/{sha256(path.read_bytes()).hexdigest()}.mp4"
        error = "Invalid data found"
    else:
        relative = video(path, frames=1)
        error = "Unexpected video grid"
    row = qa("T1", "range", video=relative)
    destination = tmp_path / "r17-development-pilot-rejected"
    with pytest.raises((OSError, ValueError), match=error):
        export.export_pilot(destination, build([row]), [row["id"]], {relative: path})
    assert not destination.exists()
    assert not list(tmp_path.glob(".r17-development-*"))


@pytest.mark.parametrize("failure", ["extra_token", "unsafe_path", "ids_changed"])
def test_rejects_teacher_output_tampering_before_preflight(tmp_path, media, monkeypatch, failure):
    relative = next(iter(media))
    row = qa("T1", "range", video=relative)
    original_run = export._run

    def corrupt(command, staging):
        assert Path(command[0]).name == "spatial-qa-export"
        result = original_run(command, staging)
        dataset = Path(command[command.index("--output") + 1])
        if failure == "ids_changed":
            path = dataset / "manifest.json"
            data = read(path)
            data["selected_qa_ids"] = ["stale"]
        else:
            path = dataset / "train.json"
            data = read(path)
            if failure == "extra_token":
                data[0]["messages"][0]["content"] += "<video>"
            else:
                data[0]["videos"] = ["../outside.mp4"]
        path.write_text(json.dumps(data), encoding="utf-8")
        return result

    monkeypatch.setattr(export, "_run", corrupt)
    destination = tmp_path / "r17-development-pilot-rejected"
    with pytest.raises(ValueError, match="frozen (ordered ShareGPT rows|data manifest)"):
        export.export_pilot(destination, build([row]), [row["id"]], media)
    assert not destination.exists()
