"""Synthetic negative controls for the matched training and evaluation contracts."""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import answer_correction as demo
from correction_contract import (
    GROUPS,
    check_execution,
    control_digest,
    digest,
    evaluate,
    project,
    training_pair,
    validate_inputs,
    verify_pair,
)


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixture")
    return demo.fixture(root)


@pytest.fixture
def items(generated):
    return deepcopy(generated[0])


def prepare(items, decisions=None):
    labels = demo.decisions(items) if decisions is None else decisions
    return training_pair(items, validate_inputs(items), labels, digest(labels))


def test_end_to_end_generated_only(tmp_path):
    result = demo.rehearse(tmp_path)
    assert result["formal_ready"] is result["training_supported"] is False
    assert result["model_invocations"] == result["training_invocations"] == 0
    assert result["training_decisions"] == {"K": 1, "C": 1, "X": 1, "U": 1}
    assert result["retained_per_arm"] == result["instructor_preflights"] == 2
    assert result["answer_changes"] == 1
    outcome = result["synthetic_arithmetic"]["overall"]
    assert outcome["improved"] == 2 and outcome["regressed"] == 1
    assert outcome["c_minus_b_pp"] == 25 and outcome["n"] == 4
    assert not (tmp_path / "A").exists()


@pytest.mark.parametrize("command", ["train", "formal", "evaluate"])
def test_no_formal_entrypoint(command):
    run = subprocess.run([sys.executable, "-B", demo.__file__, command], check=False, capture_output=True)
    assert run.returncode == 2 and b"invalid choice" in run.stderr


@pytest.mark.parametrize(
    "field,value",
    [
        ("source", "DORA-44473453"),
        ("source", "44469489"),
        ("route", "Chiang-Mai"),
        ("source", "https://www.youtube.com/watch?v=jyxIRzlkO_g"),
        ("scene", "Zürich Spiegelgasse"),
        ("route", "Mexico City Eje Central"),
        ("source", "Sousse El Kobba"),
        ("source", "Venice"),
        ("source_sha256", GROUPS["known_sha256"][0]),
        ("video_sha256", GROUPS["known_sha256"][1]),
        ("task", "T2"),
        ("version", "old"),
        ("id", "case-3"),
        ("stem", "<video>text"),
        ("options", ["Right", "Right"]),
        ("times_ms", [800]),
        ("times_ms", [False]),
        ("samples", []),
        ("source_sha256", "bad"),
        ("route", " "),
    ],
)
def test_reject_invalid_inventory(items, field, value):
    items[0][field] = value
    with pytest.raises(ValueError):
        validate_inputs(items)


@pytest.mark.parametrize("field", ["route", "scene", "source", "video_sha256", "source_sha256", "samples"])
def test_cross_split_even_from_excluded_rows(items, field):
    # An excluded training candidate must still participate in split checks.
    items[-1][field] = items[2][field]
    with pytest.raises(ValueError):
        validate_inputs(items)


def test_source_to_clip_and_frame_leakage(items):
    items[0]["source_sha256"] = digest("an original distinct from its clip")
    items[-1]["video_sha256"] = items[0]["source_sha256"]
    with pytest.raises(ValueError, match="Cross-split"):
        validate_inputs(items)


@pytest.mark.parametrize("change", ["input_order", "stem", "options", "rgb", "decision", "media"])
def test_frozen_digest_blocks_joint_drift(items, change):
    frozen = validate_inputs(items)
    labels = demo.decisions(items)
    lock = digest(labels)
    if change == "input_order":
        items.reverse()
    elif change == "stem":
        items[0]["stem"] += " Again?"
    elif change == "options":
        items[0]["options"].reverse()
    elif change == "rgb":
        items[0]["samples"][0]["rgb_sha256"] = digest("other frame")
    elif change == "media":
        items[0]["video_sha256"] = digest("other encoding")
    else:
        labels[items[0]["id"]]["verdict"] = "X"
    with pytest.raises(ValueError, match="freeze"):
        training_pair(items, frozen, labels, lock)


@pytest.mark.parametrize(
    "field,value",
    [("initial", "D"), ("final", ""), ("lock_sha256", None), ("input_sha256", "a" * 64), ("verdict", "C")],
)
def test_inconsistent_decisions(items, field, value):
    labels = demo.decisions(items)
    labels[items[0]["id"]][field] = value
    with pytest.raises(ValueError):
        prepare(items, labels)


def test_empty_or_missing_training_rows(items):
    labels = demo.decisions(items)
    for row in labels.values():
        row["verdict"] = "X"
    with pytest.raises(ValueError, match="eligible"):
        prepare(items, labels)
    labels.popitem()
    with pytest.raises(ValueError, match="coverage"):
        prepare(items, labels)


def test_common_dataset_is_not_a_zero_effect(items, tmp_path, monkeypatch):
    labels = demo.decisions(items)
    for row in labels.values():
        if row["verdict"] == "C":
            row.update(verdict="K", final=row["initial"])
    rows, changed, _ = prepare(items, labels)
    assert changed == [] and project(rows, "B") == project(rows, "C")
    plans = demo.mock_controls(rows)
    assert check_execution(rows, plans, control_digest(plans["B"])) is None
    monkeypatch.setattr(demo, "decisions", lambda _: labels)
    result = demo.rehearse(tmp_path)
    assert result["correction_effect"] == "unidentifiable" and result["scores"] is None


@pytest.mark.parametrize("change", ["row_order", "question", "key", "wrong_answer", "video", "both"])
def test_projection_rejects_drift(items, change):
    rows, changed, _ = prepare(items)
    arms = {arm: project(rows, arm) for arm in "BC"}
    if change == "row_order":
        arms["C"].reverse()
    elif change == "question":
        arms["C"][0]["messages"][0]["content"] += "!"
    elif change == "key":
        arms["B"][0]["id"] = "extra metadata"
    elif change == "wrong_answer":
        arms["C"][1] = deepcopy(arms["B"][1])
    elif change == "video":
        arms["B"][0]["videos"] = ["../file.mp4"]
    else:
        for arm in arms.values():
            arm[0]["messages"][0]["content"] += "!"
    with pytest.raises(ValueError, match="projection"):
        verify_pair(rows, changed, arms)


@pytest.mark.parametrize("change", ["mutate", "traversal", "extra", "tags", "symlink"])
def test_export_evidence_is_checked_on_disk(tmp_path, items, generated, change):
    rows, _, _ = prepare(items)
    target = tmp_path / "arm"
    demo.export_fixture(target, rows, generated[1], "B")
    clip = next((target / "videos").glob("*.mp4"))
    if change == "mutate":
        clip.write_bytes(clip.read_bytes() + b"extra")
    elif change == "traversal":
        doc = target / "train.json"
        data = json.loads(doc.read_bytes())
        data[0]["videos"] = ["../outside.mp4"]
        doc.write_text(json.dumps(data))
    elif change == "extra":
        (target / "gold.json").write_text("[]")
    elif change == "tags":
        (target / "dataset_info.json").write_text("{}")
    elif change == "symlink":
        clip.unlink()
        clip.symlink_to(generated[1][clip.stem])
    with pytest.raises(ValueError):
        demo.inspect_package(target, rows)


@pytest.mark.parametrize(
    "field",
    [
        "seed",
        "steps",
        "runtime_sha256",
        "base_sha256",
        "initial_state_sha256",
        "sampler_sha256",
        "resolved_config_sha256",
        "optimizer_sha256",
        "trace",
        "prefix_sha256",
        "loss_mask_sha256",
        "answer_tokens",
    ],
)
def test_matched_run_controls(items, field):
    rows, _, _ = prepare(items)
    plans = demo.mock_controls(rows)
    frozen = control_digest(plans["B"])
    c = plans["C"]
    if field == "trace":
        c["trace"][0].reverse()
    elif field in ("prefix_sha256", "loss_mask_sha256", "answer_tokens"):
        c["trace"][0][0][field] = 2 if field == "answer_tokens" else digest("drift")
    else:
        c[field] = 2 if field in ("seed", "steps") else digest("drift")
    with pytest.raises(ValueError):
        check_execution(rows, plans, frozen)
    plans["B"] = deepcopy(c)
    for exposure, (_, initial, _) in zip(plans["B"]["trace"][0], rows, strict=True):
        exposure["supervised_choice"] = initial
    with pytest.raises(ValueError):
        check_execution(rows, plans, frozen)


def test_skipped_correction_fails_even_when_loaders_match(items):
    rows, _, _ = prepare(items)
    plans = demo.mock_controls(rows)
    for plan in plans.values():
        plan["trace"][0].pop()
    with pytest.raises(ValueError, match="missing"):
        check_execution(rows, plans, control_digest(plans["B"]))


@pytest.mark.parametrize(
    "change",
    [
        "gold",
        "arm",
        "holdout_sha256",
        "model_sha256",
        "decoding_sha256",
        "receipt",
        "base",
        "no_intervention",
    ],
)
def test_heldout_and_model_binding(items, change):
    base = digest("base")
    gold, runs, checkpoints, decoding = demo.mock_evaluation(items, base)
    lock = digest(gold)
    if change == "gold":
        gold[items[-1]["id"]]["answer"] = "A"
    elif change == "receipt":
        gold[items[-1]["id"]]["locks"] = [digest("same")] * 2
        lock = digest(gold)
    elif change == "base":
        base = digest("different")
    elif change == "no_intervention":
        base = None
    else:
        runs["A"][change] = digest("different")
    with pytest.raises(ValueError):
        evaluate(
            items,
            validate_inputs(items),
            gold,
            runs,
            checkpoints,
            decoding,
            base_sha256=base,
            gold_sha256=lock,
        )


def test_label_cache_cross_talk_and_swapped_answers(items):
    rows, _, _ = prepare(items)
    plans = demo.mock_controls(rows)
    fingerprint = control_digest(plans["B"])
    assert fingerprint == control_digest(plans["C"])
    with pytest.raises(ValueError, match="supervision"):
        check_execution([(x, c, b) for x, b, c in rows], plans, fingerprint)
    plans["C"] = deepcopy(plans["B"])
    with pytest.raises(ValueError, match="supervision"):
        check_execution(rows, plans, fingerprint)


def test_unsupervised_answer_and_wrong_input(items):
    rows, _, _ = prepare(items)
    plans = demo.mock_controls(rows)
    for key, bad in [("answer_tokens", 0), ("supervised_choice", None), ("input_sha256", digest("other"))]:
        changed = deepcopy(plans)
        for arm in changed.values():
            arm["trace"][0][1][key] = bad
        with pytest.raises(ValueError, match="supervision"):
            check_execution(rows, changed, control_digest(changed["B"]))


def test_duplicate_prompt_under_new_id(items):
    duplicate = deepcopy(items[-1])
    duplicate["id"] = "duplicate-with-a-new-id"
    duplicate["options"].reverse()
    with pytest.raises(ValueError, match="Duplicate prompt"):
        validate_inputs(items + [duplicate])


def test_route_aliases_cannot_change_the_reporting_groups(items):
    items[-1]["route"] = items[-1]["route"].upper()
    with pytest.raises(ValueError, match="canonical"):
        validate_inputs(items)


def test_hidden_time_metadata_does_not_make_a_new_question(items):
    duplicate = deepcopy(items[0])
    duplicate.update(id="alias", times_ms=[500])
    with pytest.raises(ValueError, match="Duplicate prompt"):
        validate_inputs(items + [duplicate])
