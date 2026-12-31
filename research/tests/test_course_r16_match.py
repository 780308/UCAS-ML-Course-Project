"""Exercise native result pairing with generated PNGs and synthetic receipts."""

import json

from PIL import Image
import pytest

from course_r16_match import match, verify, verify_lock
from course_r16_vlm import MAX_INPUT, MAX_NEW, MODEL_TYPES, digest


def write(path, data):
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def receipt(folder):
    entries = sorted(path for path in folder.iterdir() if path.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text(
        "".join(f"{digest(path.read_bytes())}  {path.name}\n" for path in entries),
        encoding="utf-8",
    )


def native(folder, family, rows, *, replies=None):
    folder.mkdir()
    write(folder / "requests.json", rows)
    metrics = {
        "prepare_only": replies is None,
        "smoke": False,
        "status": "complete",
        "family": family,
        "model_dir": f"/models/{family}",
        "model_type": MODEL_TYPES[family],
        "config_sha256": digest(family.encode()),
        "versions": {"transformers": "example"},
        "tokenizer": f"{family} tokenizer",
        "processor": f"{family} processor",
        "image_processor": "image processor",
        "image_processor_size": {"shortest_edge": 128, "longest_edge": 100_000},
        "max_input_tokens": MAX_INPUT,
        "max_new_tokens": MAX_NEW,
        "requests": len(rows),
        "fits": sum(row["fits"] for row in rows),
    }
    if replies is not None:
        metrics.update(
            precision="torch.bfloat16", attention="sdpa",
            logical_device="cuda:0", device="NVIDIA GeForce RTX 4090",
        )
        write(folder / "results.json", replies)
        (folder / "responses.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in replies), encoding="utf-8"
        )
    write(folder / "metrics.json", metrics)
    receipt(folder)
    return folder


def item(request, width, *, system="Frozen instruction"):
    return {
        "id": request["id"],
        "image_sha256": [digest(path.read_bytes()) for path in request.get("image_paths", [])],
        "prompt_sha256": digest(request["prompt"].encode("utf-8")),
        "system_sha256": digest(system.encode("utf-8")),
        "source_image_wh": [[56, 28]],
        "processed_image_wh": [[56, 28]],
        "image_grid_thw": [[1, 2, 4]],
        "visual_tokens": 2,
        "visual_tokens_per_image": [2],
        "text_and_special_tokens": width - 2,
        "input_tokens": width,
        "fits": width <= MAX_INPUT,
    }


@pytest.fixture
def data(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    rows, requests = [], []
    for key, color in (("x", "red"), ("y", "blue"), ("z", "green")):
        path = assets / (key + ".png")
        Image.new("RGB", (56, 28), color=color).save(path)
        request = {"id": key, "images": [str(path)], "prompt": f"Inspect candidate {key}."}
        rows.append(item({**request, "image_paths": [path]}, 100))
        requests.append(request)
    request_path = assets / "input.json"
    write(request_path, requests)
    return request_path, rows, requests


def prep_pair(tmp_path, rows, other):
    return native(tmp_path / "p7", "7b", rows), native(tmp_path / "p8", "8b", other)


def reply(row, *, count=8, finish="stop"):
    return {
        "id": row["id"], "text": "Sample result.",
        "input_tokens": row["input_tokens"], "visual_tokens": row["visual_tokens"],
        "new_tokens": count, "seconds": 0.1, "finish": finish,
    }


def test_whole_group_overflow_and_match_inference(tmp_path, data):
    request_path, rows, requests = data
    other = [rows[0], {**rows[1], "input_tokens": MAX_INPUT + 1,
                      "text_and_special_tokens": MAX_INPUT - 1, "fits": False}, rows[2]]
    p7, p8 = prep_pair(tmp_path, rows, other)
    out = tmp_path / "locked"
    paired = match(request_path, p7, p8, out)
    assert [g["included"] for g in paired["groups"]] == [True, False, True]
    assert json.loads((out / "requests.json").read_text()) == [requests[0], requests[2]]
    assert verify_lock(out) == paired
    chosen = [rows[0], rows[2]]
    outputs = [reply(row) for row in chosen]
    i7 = native(tmp_path / "i7", "7b", chosen, replies=outputs)
    i8 = native(tmp_path / "i8", "8b", chosen, replies=outputs)
    assert verify(out, i7, i8) == {"7b": outputs, "8b": outputs}


def test_system_order_and_pixels_must_match(tmp_path, data):
    request_path, rows, _ = data
    p7 = native(tmp_path / "p7", "7b", rows)
    reversed_prep = native(tmp_path / "reversed", "8b", list(reversed(rows)))
    with pytest.raises(ValueError, match="Ordered group universe"):
        match(request_path, p7, reversed_prep, tmp_path / "locked")
    different_system = [{**row, "system_sha256": digest(b"Different")} for row in rows]
    wrong_system = native(tmp_path / "different-system", "8b", different_system)
    with pytest.raises(ValueError, match="system instructions differ"):
        match(request_path, p7, wrong_system, tmp_path / "locked")
    shifted = [{**row, "image_sha256": [digest(b"different")]} for row in rows]
    wrong_asset = native(tmp_path / "shifted", "8b", shifted)
    with pytest.raises(ValueError, match="differs from native preflight"):
        match(request_path, p7, wrong_asset, tmp_path / "locked")


def test_external_asset_requires_explicit_root_and_symlinks_fail(tmp_path, data):
    request_path, rows, requests = data
    p7, p8 = prep_pair(tmp_path, rows, rows)
    external_requests = tmp_path / "different"
    external_requests.mkdir()
    relocated = external_requests / request_path.name
    write(relocated, requests)
    with pytest.raises(ValueError, match="outside the frozen asset root"):
        match(relocated, p7, p8, tmp_path / "locked")
    assert match(relocated, p7, p8, tmp_path / "locked", asset_root=tmp_path)["included_count"] == 3
    link = request_path.parent / "alias.png"
    link.symlink_to(requests[0]["images"][0])
    requests[0]["images"] = [str(link)]
    write(request_path, requests)
    with pytest.raises(ValueError, match="canonical absolute path"):
        match(request_path, p7, p8, tmp_path / "second-lock")


def test_lock_rejects_request_or_preflight_drift(tmp_path, data):
    request_path, rows, _ = data
    p7, p8 = prep_pair(tmp_path, rows, rows)
    out = tmp_path / "locked"
    match(request_path, p7, p8, out)
    lock = out / "requests.json"
    original = lock.read_text()
    lock.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="request body or pair ledger changed"):
        verify_lock(out)
    lock.write_text(original, encoding="utf-8")
    metrics = p8 / "metrics.json"
    metrics.write_text(metrics.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact digest mismatch"):
        verify_lock(out)


def test_check_rejects_changed_preflight_even_if_inference_receipt_matches(tmp_path, data):
    request_path, rows, _ = data
    p7, p8 = prep_pair(tmp_path, rows, rows)
    out = tmp_path / "locked"
    match(request_path, p7, p8, out)
    changed = [{**row, "input_tokens": 101, "text_and_special_tokens": 99} for row in rows]
    i7 = native(tmp_path / "i7", "7b", changed, replies=[reply(row) for row in changed])
    i8 = native(tmp_path / "i8", "8b", rows, replies=[reply(row) for row in rows])
    with pytest.raises(ValueError, match="differs from frozen preflight"):
        verify(out, i7, i8)


def test_check_rejects_misordered_responses_and_improper_truncation(tmp_path, data):
    request_path, rows, _ = data
    p7, p8 = prep_pair(tmp_path, rows, rows)
    out = tmp_path / "locked"
    match(request_path, p7, p8, out)
    replies = [reply(row) for row in rows]
    i7 = native(tmp_path / "i7", "7b", rows, replies=replies)
    reverse = native(tmp_path / "reverse", "8b", rows, replies=list(reversed(replies)))
    with pytest.raises(ValueError, match="misaligned inference response"):
        verify(out, i7, reverse)
    fake_short = [{**row, "finish": "length"} for row in replies]
    short = native(tmp_path / "short", "8b", rows, replies=fake_short)
    with pytest.raises(ValueError, match="misaligned inference response"):
        verify(out, i7, short)


def test_all_excluded_or_empty_are_valid_zero_call_locks(tmp_path, data):
    request_path, rows, _ = data
    too_long = [{**row, "input_tokens": MAX_INPUT + 1,
                 "text_and_special_tokens": MAX_INPUT - 1, "fits": False} for row in rows]
    p7, p8 = prep_pair(tmp_path, too_long, rows)
    out = tmp_path / "locked"
    match(request_path, p7, p8, out)
    assert verify_lock(out)["included_count"] == 0
    with pytest.raises(ValueError, match="No scheduled common request"):
        verify(out, p7, p8)
    empty = request_path.parent / "empty.json"
    write(empty, [])
    e7 = native(tmp_path / "e7", "7b", [])
    e8 = native(tmp_path / "e8", "8b", [])
    new = tmp_path / "empty-locked"
    match(empty, e7, e8, new)
    assert verify_lock(new)["excluded_count"] == 0
