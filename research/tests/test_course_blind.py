"""Synthetic checks for the offline course review and two-sheet lock gate."""

from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_blind import (
    BATCH_SIZES, BATCHES, CHOICES, INDICES, additional_sight_order, build_package,
    canonical_bytes, canonical_projection, digest, file_digest, main, png_digest,
    public_packet, read_json, shuffle_additional, validate_lock, verify_locks, write_new_json,
)


ANSWERED = "2026-12-28T11:31:00.000Z"
SEALED = "2026-12-28T11:32:00.000Z"


def register():
    return {
        "schema": 1,
        "batches": {
            batch: {"packet_sha256": digest(batch.encode()),
                    "items": [{"item": f"{batch_idx * 100 + i:016x}", "task": tuple(CHOICES)[i % 4]}
                              for i in range(count)]}
            for batch_idx, (batch, count) in enumerate(BATCH_SIZES.items())
        },
    }


def sign(payload):
    payload.pop("sha256", None)
    payload["sha256"] = digest(canonical_bytes(payload))
    return payload


def synth_lock(batch, expected, reviewer_code="local-test"):
    return sign({
        "schema": 1, "kind": "lock", "batch": batch, "packet_sha256": expected["packet_sha256"],
        "reviewer": {"code": reviewer_code, "prior_exposure": "unsure"}, "sealed_at": SEALED,
        "responses": [{
            "item": item["item"], "disposition": "answered",
            "value": CHOICES[item["task"]][0] if item["task"] != "T1" else "0.00",
            "answered_at": ANSWERED,
        } for item in expected["items"]],
    })


def test_valid_lock_and_special_disposition():
    batch = "representatives"
    expected = register()["batches"][batch]
    lock = synth_lock(batch, expected)
    lock["responses"][0].update(disposition="no_correct_option", value=None)
    result = validate_lock(sign(lock), expected, batch)
    assert result["responses"] == 23
    assert result["sealed_at"] == SEALED
    assert result["reviewer"] == {"code": "local-test", "prior_exposure": "unsure"}
    assert result["packet_sha256"] == expected["packet_sha256"]
    assert "value" not in result and "disposition" not in result


@pytest.mark.parametrize(("edit", "message"), [
    (lambda lock: lock.update(kind="draft"), "different packet or batch"),
    (lambda lock: lock["responses"].clear(), "every response"),
    (lambda lock: lock["responses"].pop(), "every response"),
    (lambda lock: lock["responses"].__setitem__(1, deepcopy(lock["responses"][0])), "frozen queue"),
    (lambda lock: lock["responses"].reverse(), "frozen queue"),
    (lambda lock: lock["responses"][0].update(value=""), "Invalid distance"),
    (lambda lock: lock["responses"][0].update(value="Infinity"), "Invalid distance"),
    (lambda lock: lock["responses"][0].update(value="-0.2"), "Invalid distance"),
    (lambda lock: lock["responses"][0].update(value="1.2\n"), "Invalid distance"),
    (lambda lock: lock["responses"][1].update(value="backward"), "Invalid categorical"),
    (lambda lock: lock["responses"][1].update(disposition="unlikely"), "Unknown disposition"),
    (lambda lock: lock["responses"][1].update(disposition="insufficient_evidence"), "carrying a value"),
    (lambda lock: lock["responses"][2].update(answered_at="2026-12-29T00:00:00.000Z"), "after its seal"),
    (lambda lock: lock["responses"][2].update(answered_at="2026-12-28T11:31:00Z"), "Invalid UTC"),
    (lambda lock: lock["reviewer"].update(code=""), "reviewer code"),
    (lambda lock: lock["reviewer"].update(code="person@example.com"), "reviewer code"),
    (lambda lock: lock["reviewer"].update(prior_exposure=""), "prior exposure"),
    (lambda lock: lock.update(packet_sha256="0" * 64), "different packet or batch"),
])
def test_refuse_invalid_lock_even_after_resigning(edit, message):
    batch = "representatives"
    expected = register()["batches"][batch]
    lock = synth_lock(batch, expected)
    edit(lock)
    with pytest.raises(ValueError, match=message):
        validate_lock(sign(lock), expected, batch)


def test_refuse_lock_with_changed_digest():
    batch = "additional"
    expected = register()["batches"][batch]
    lock = synth_lock(batch, expected)
    lock["responses"][0]["value"] = "1.00"
    with pytest.raises(ValueError, match="Lock digest mismatch"):
        validate_lock(lock, expected, batch)


@pytest.fixture
def files(tmp_path):
    receipt = register()
    receipt_path = tmp_path / "receipt.json"
    write_new_json(receipt_path, receipt)
    paths = {batch: tmp_path / f"{batch}.json" for batch in BATCHES}
    for batch, path in paths.items():
        write_new_json(path, synth_lock(batch, receipt["batches"][batch], reviewer_code=batch))
    return receipt_path, paths


def cli_args(receipt, paths, receipt_hash=None):
    return ["verify-locks", "--receipt", str(receipt),
            "--receipt-sha256", receipt_hash or file_digest(receipt),
            "--representatives", str(paths["representatives"]),
            "--additional", str(paths["additional"])]


def test_two_complete_registered_locks(files, capsys):
    receipt, paths = files
    main(cli_args(receipt, paths))
    out = json.loads(capsys.readouterr().out)
    assert [x["responses"] for x in out["verified"]] == [23, 26]
    assert out["same_reported_reviewer_code"] is False
    assert out["prior_exposure_is_self_reported"] is True
    assert {x["reviewer"]["code"] for x in out["verified"]} == set(BATCHES)


def test_refuse_missing_second_lock_and_print_no_partial_receipt(files, capsys):
    receipt, paths = files
    paths["additional"].unlink()
    with pytest.raises(SystemExit) as exc:
        main(cli_args(receipt, paths))
    assert exc.value.code == 1 and capsys.readouterr().out == ""


def test_refuse_wrong_receipt_fingerprint(files, capsys):
    receipt, paths = files
    with pytest.raises(SystemExit) as exc:
        main(cli_args(receipt, paths, receipt_hash="0" * 64))
    result = capsys.readouterr()
    assert exc.value.code == 1 and result.out == ""
    assert "preregistered SHA-256" in result.err


def test_refuse_truncated_matching_receipt_and_lock(files, capsys):
    receipt_path, paths = files
    receipt = read_json(receipt_path)
    receipt["batches"]["representatives"]["items"].pop()
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    paired_lock = synth_lock("representatives", receipt["batches"]["representatives"])
    paths["representatives"].write_text(json.dumps(paired_lock), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        main(cli_args(receipt_path, paths))
    result = capsys.readouterr()
    assert exc.value.code == 1 and result.out == ""
    assert "Incomplete or invalid registered packet" in result.err


def test_refuse_duplicate_id_across_private_batches(files):
    receipt_path, paths = files
    receipt = read_json(receipt_path)
    receipt["batches"]["additional"]["items"][0] = receipt["batches"]["representatives"]["items"][0]
    with pytest.raises(ValueError, match="duplicate registered anonymous ID"):
        verify_locks(receipt, paths)


def test_canonical_projection_excludes_labels_and_geometry(tmp_path):
    source = tmp_path / "canonical.json"
    write_new_json(source, [{"id": "private", "task": "T1", "video_path": "private.mp4",
                             "question": "A synthetic question?", "answer": "123",
                             "metadata": {"object_ids": ["p", "q"], "timestamps_s": [1],
                                          "geometry": "private"}}])
    row, = canonical_projection(source)
    assert set(row) == {"id", "task", "video_path", "question", "metadata"}
    assert set(row["metadata"]) == {"timestamps_s", "object_ids"}


def test_seeded_order_breaks_adjacent_repeats():
    ids = {f"synthetic-{i}": i % 3 for i in range(9)}
    coverage = {key: {"group_representative": group} for key, group in ids.items()}
    rows = {key: {"question": f"Synthetic question {group}?"} for key, group in ids.items()}
    order, attempt = shuffle_additional(sorted(ids), coverage, rows)
    assert (order, attempt) == shuffle_additional(sorted(ids), coverage, rows)
    assert set(order) == set(ids)
    assert all(ids[a] != ids[b] for a, b in zip(order, order[1:]))


def test_public_package_uses_only_allowlisted_question_and_frame_data(tmp_path):
    previous = tmp_path / "previous"
    frames = previous / "sampled/1"
    frames.mkdir(parents=True)
    entry = {"ordinal": 1, "frames": []}
    for i, index in enumerate(INDICES):
        path = frames / f"{index:03d}.png"
        image = Image.new("RGB", (2, 2), (i, 0, 0))
        image.save(path)
        entry["frames"].append({"index": index, "seconds": index / 15,
                                "png_sha256": png_digest(path, [2, 2], digest(image.tobytes()))})
    clip = "a" * 16
    expected = register()["batches"]
    frozen = {"clips": {clip: entry}, "coverage": {}, "batches": {}}
    for batch, batch_receipt in expected.items():
        frozen["batches"][batch] = [{
            **item, "clip": clip, "canonical_id": "PRIVATE_KEY_" + item["item"],
            "question": "Synthetic & original prompt?",
        } for item in batch_receipt["items"]]
    representative = frozen["batches"]["representatives"][0]
    for item in frozen["batches"]["additional"]:
        frozen["coverage"][item["canonical_id"]] = {"group_representative": representative["canonical_id"],
                                                     "question_times_s": [1.5]}
    sight = additional_sight_order(frozen)
    assert all(set(row) == {"item", "task", "question", "clip_ordinal",
                            "representative_item", "question_times_s"} for row in sight)
    assert len(sight) == 26 and sight[0]["representative_item"] == representative["item"]

    packet = public_packet(frozen, "representatives")
    assert set(packet) == {"schema", "batch", "items", "choices", "dispositions", "packet_sha256"}
    assert set(packet["items"][0]) == {"item", "task", "question", "frames"}
    assert set(packet["items"][0]["frames"][0]) == {"image", "seconds"}
    output = tmp_path / "packet.zip"
    receipt = build_package(frozen, previous, output)
    assert receipt["archive_sha256"] == file_digest(output)
    with ZipFile(output) as package:
        assert set(package.namelist()) == {
            "index.html", "representatives.html", "additional.html",
            *(f"frames/{clip}/{i}.png" for i in range(1, 9)),
        }
        assert package.read(f"frames/{clip}/3.png") == (frames / "128.png").read_bytes()
        home = package.read("index.html").decode("utf-8")
        assert "Each reviewer should use a separate browser profile." in home
        assert "another reviewer&#x27;s draft or sealed sheet" in home
        for batch in BATCHES:
            page = package.read(batch + ".html").decode("utf-8")
            assert "PRIVATE_KEY_" not in page
            assert "representative_item" not in page
            assert "png_sha256" not in page
            assert '"question":"Synthetic & original prompt?"' in page
            assert "connect-src 'none'" in page
            help_text = re.search(r'<p id="meters-help"[^>]*>([^<]+)</p>', page).group(1)
            assert "nonnegative decimal in meters" in help_text
            assert not re.search(r"\d", help_text)
            input_tag = re.search(r'<input\b[^>]*id="meters"[^>]*>', page).group(0)
            assert "placeholder" not in input_tag and 'value="' not in input_tag
