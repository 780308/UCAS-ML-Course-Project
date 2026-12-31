"""Replay teacher export semantics on synthetic sources with independent pins."""

import json
from hashlib import sha256

import pytest
import test_course_r17_handoff as fixtures
from course_r17_handoff import HandoffError
from course_r17_transfer import main, target_paths, verify_transfer
from spatial_pipeline.qa.llamafactory import export
from test_course_r17_handoff import training_files, write_training

# Share the original synthetic fixtures without changing their sealed module.
teacher_files = fixtures.teacher_files
code_zip = fixtures.code_zip
synthetic_media = fixtures.synthetic_media


def pin(path):
    return path, sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "code,work,run,model",
    [
        ("/code", "/code", "train", None),
        ("/code", "/code", "eval", None),
        ("/code", "/code/work", "val100", None),
        ("/code", "/code/work", "train_1000", None),
        ("/code", "/code/work", "run", "/code/work/val100/source"),
        ("/code", "/code/work", "run", "/code/work/run/adapter"),
        ("/code", "/code/work", "run", "/code"),
        ("/work/run/sub", "/work", "run", None),
        ("/work/train_1000/sub", "/work", "run", None),
        ("/work/val100", "/work", "run", None),
        ("/code", "/code/eval/another", "run", None),
        ("/code", "/code/train", "run", None),
    ],
)
def test_overlapping_paths(code, work, run, model):
    with pytest.raises(HandoffError, match="overlap"):
        target_paths(code, work, run, model)


@pytest.mark.parametrize("model", [None, "/mounted/base"])
def test_regular_code_and_work_layout(model):
    roots = target_paths("/gemini/code", "/gemini/code/course_work", "run01", model)
    assert len(roots) == 5 + int(model is not None)


def test_static_inputs_do_not_claim_evidence(tmp_path, code_zip, synthetic_media):
    train = write_training(tmp_path / "train.zip", training_files(synthetic_media))
    result = verify_transfer(train, code_zip)
    assert result["original_receipts_and_domains_checked"] is False
    assert result["training"]["ordered_canonical_binding_checked"] is False
    assert any("legal answer" in v for v in result["pending_checks"])
    with pytest.raises(HandoffError):
        verify_transfer(train, code_zip, sources=[("missing", "unverified")])


def test_cli_without_sources(tmp_path, code_zip, synthetic_media, capsys):
    train = write_training(tmp_path / "train.zip", training_files(synthetic_media))
    argv = ["--train-zip", str(train), "--code-zip", str(code_zip)]

    assert main(argv) == 0
    pending = capsys.readouterr()
    assert not pending.err
    result = json.loads(pending.out)
    assert result["original_receipts_and_domains_checked"] is False
    assert result["training"]["ordered_canonical_binding_checked"] is False
    assert result["all_selected_media_pinned"] is False
    assert result["unbound_selected_media"] is None
    assert any("legal answer" in check for check in result["pending_checks"])

    with pytest.raises(SystemExit) as error:
        main([*argv, "--require-source-binding"])
    assert error.value.code == 2
    failed = capsys.readouterr()
    assert not failed.out
    assert "Source binding is incomplete" in failed.err
    assert str(tmp_path) not in failed.err


def test_strict_cli_redacts_source_read_error(tmp_path, capsys, monkeypatch):
    selection = tmp_path / "synthetic-selection.json"
    selection.write_text("[]")
    path, digest = pin(selection)

    def deny_read(input_path):
        raise PermissionError(f"Cannot read {input_path}")

    monkeypatch.setattr(type(path), "read_bytes", deny_read)
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--train-zip",
                str(tmp_path / "train.zip"),
                "--code-zip",
                str(tmp_path / "code.zip"),
                "--source",
                str(tmp_path / "source.json"),
                digest,
                "--ordered-ids",
                str(path),
                digest,
                "--require-source-binding",
            ]
        )
    assert error.value.code == 2
    failed = capsys.readouterr()
    assert not failed.out
    assert failed.err == "Cannot verify the frozen source inputs.\n"


@pytest.fixture(params=[False, True], ids=["generic", "digest-named"])
def frozen_selection(request, tmp_path, synthetic_media):
    named = request.param
    sources = []
    ids = []
    media = []
    for index, payload in enumerate(synthetic_media.values()):
        folder = tmp_path / f"source{index}"
        folder.mkdir()
        rel = f"videos/{sha256(payload).hexdigest()}.mp4" if named else "scene.mp4"
        (folder / rel).parent.mkdir(exist_ok=True)
        (folder / rel).write_bytes(payload)
        media.append(pin(folder / rel))
        src = folder / "qa_pairs.json"
        rows = [
            {
                "id": f"key-{index}-{i}",
                "task": "T2",
                "answer": "front-left",
                "answer_type": "categorical",
                "metadata": {},
                "video_path": rel,
                "question": f"Synthetic exercise {i}?",
            }
            for i in range(501)
        ]
        src.write_text(json.dumps(rows))
        sources.append(src)
        ids.extend(r["id"] for r in rows[1:])
    selection = tmp_path / "selected.json"
    selection.write_text(json.dumps(ids))
    dataset = tmp_path / "teacher"
    export(sources, dataset, "spatial_qa", set(ids))
    files = {
        f.relative_to(dataset).as_posix(): f.read_bytes()
        for f in dataset.rglob("*")
        if f.is_file()
    }
    train = write_training(tmp_path / "sim.zip", files)
    return named, sources, selection, media, train, files


def test_cli_source_binding(frozen_selection, code_zip, capsys):
    named, sources, selection, media, train, _ = frozen_selection
    argv = ["--train-zip", str(train), "--code-zip", str(code_zip)]
    for path, digest in map(pin, sources):
        argv.extend(("--source", str(path), digest))
    path, digest = pin(selection)
    argv.extend(("--ordered-ids", str(path), digest))

    assert main(argv) == 0
    pending = capsys.readouterr()
    assert not pending.err
    result = json.loads(pending.out)
    assert result["original_receipts_and_domains_checked"] is True
    assert result["training"]["ordered_canonical_binding_checked"] is True
    assert result["all_selected_media_pinned"] is named
    assert result["unbound_selected_media"] == (0 if named else len(media))

    strict = [*argv, "--require-source-binding"]
    first_path, first_digest = media[0]
    partly_pinned = [*strict, "--media", str(first_path), first_digest]
    if named:
        assert main(strict) == 0
        implicit = capsys.readouterr()
        assert not implicit.err
        assert json.loads(implicit.out) == result
    else:
        assert any("generic media paths" in check for check in result["pending_checks"])
        for missing_pins in (strict, partly_pinned):
            with pytest.raises(SystemExit) as error:
                main(missing_pins)
            assert error.value.code == 2
            failed = capsys.readouterr()
            assert not failed.out
            assert "Source binding is incomplete" in failed.err
            assert str(first_path.parent) not in failed.err
            assert first_digest not in failed.err

    second_path, second_digest = media[1]
    assert main([*partly_pinned, "--media", str(second_path), second_digest]) == 0
    complete = capsys.readouterr()
    assert not complete.err
    result = json.loads(complete.out)
    assert result["original_receipts_and_domains_checked"] is True
    assert result["training"]["ordered_canonical_binding_checked"] is True
    assert result["all_selected_media_pinned"] is True
    assert result["unbound_selected_media"] == 0
    pending_checks = " ".join(result["pending_checks"])
    for check in ("mount", "independent approval", "visual evidence", "Native loader"):
        assert check in pending_checks


def test_authenticated_full_roundtrip(tmp_path, code_zip, frozen_selection):
    named, sources, selection, media, train, files = frozen_selection
    ids = json.loads(selection.read_text())
    pins = list(map(pin, sources))
    checked = verify_transfer(train, code_zip, sources=pins, ordered_ids=pin(selection))
    assert checked["original_receipts_and_domains_checked"] is True
    assert checked["all_selected_media_pinned"] is named
    assert checked["unbound_selected_media"] == (0 if named else len(media))
    complete = verify_transfer(
        train, code_zip, sources=pins, ordered_ids=pin(selection), media_pins=media
    )
    assert complete["all_selected_media_pinned"]
    with pytest.raises(HandoffError, match="duplicated"):
        verify_transfer(
            train,
            code_zip,
            sources=pins,
            ordered_ids=pin(selection),
            media_pins=media * 2,
        )
    with pytest.raises(HandoffError, match="outside"):
        verify_transfer(
            train,
            code_zip,
            sources=pins,
            ordered_ids=pin(selection),
            media_pins=[*media, pin(selection)],
        )
    assert checked["training"]["ordered_canonical_binding_checked"] is True
    assert checked["training"]["rows"] == 1000
    assert checked["plan"]["expected_updates_if_all_rows_loaded_on_one_device"] == 250
    with pytest.raises(HandoffError, match="order"):
        verify_transfer(train, code_zip, sources=pins[::-1], ordered_ids=pin(selection))
    with pytest.raises(HandoffError, match="pin mismatch"):
        verify_transfer(
            train, code_zip, sources=pins, ordered_ids=(selection, "0" * 64)
        )
    edited = json.loads(files["manifest.json"])
    edited["sources"][0]["canonical_sha256"] = "f" * 64
    altered = write_training(
        tmp_path / "bad-manifest.zip", files | {"manifest.json": edited}
    )
    with pytest.raises(HandoffError, match="receipts"):
        verify_transfer(altered, code_zip, sources=pins, ordered_ids=pin(selection))
    source = sources[0]
    old = source.read_text()
    content = json.loads(old)
    content[10]["answer"] = "not a category"
    source.write_text(json.dumps(content))
    with pytest.raises(HandoffError, match="domain"):
        verify_transfer(
            train, code_zip, sources=list(map(pin, sources)), ordered_ids=pin(selection)
        )
    source.write_text(old)
    media[0][0].write_bytes(b"other synthetic video bytes")
    with pytest.raises(HandoffError, match="content|canonical path"):
        verify_transfer(train, code_zip, sources=pins, ordered_ids=pin(selection))
    changed = tmp_path / "synchronized"
    export(sources, changed, "spatial_qa", set(ids))
    replacement = write_training(
        tmp_path / "changed.zip",
        {
            f.relative_to(changed).as_posix(): f.read_bytes()
            for f in changed.rglob("*")
            if f.is_file()
        },
    )
    with pytest.raises(HandoffError, match="digest"):
        verify_transfer(
            replacement,
            code_zip,
            sources=pins,
            ordered_ids=pin(selection),
            media_pins=media,
        )
    if named:
        with pytest.raises(HandoffError, match="canonical path"):
            verify_transfer(
                replacement, code_zip, sources=pins, ordered_ids=pin(selection)
            )
    else:
        resumed = verify_transfer(
            replacement, code_zip, sources=pins, ordered_ids=pin(selection)
        )
        assert resumed["all_selected_media_pinned"] is False
