import copy
import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

import course_r17_handoff as handoff


REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def teacher_files():
    return {
        name: subprocess.check_output(["git", "show", f"{handoff.TEACHER_REVISION}:{name}"], cwd=REPO)
        for name in handoff.TEACHER_SHA256
    }


@pytest.fixture(scope="module")
def code_zip(teacher_files, tmp_path_factory):
    path = tmp_path_factory.mktemp("teacher") / "course_code.zip"
    handoff.package_teacher_code(path, teacher_files)
    return path


@pytest.fixture(scope="module")
def synthetic_media(tmp_path_factory):
    folder = tmp_path_factory.mktemp("synthetic-media")
    ffmpeg = Path(sys.executable).parent / "ffmpeg"
    media = {}
    for color in ("black", "white"):
        path = folder / f"{color}.mp4"
        subprocess.run([
            str(ffmpeg), "-nostdin", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", f"color=c={color}:s=64x64:r=2", "-frames:v", "8", "-threads", "1",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ], check=True, timeout=20)
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        media[f"videos/{digest}.mp4"] = payload
    return media


def training_files(media, *, samples=1000, registry="spatial_qa"):
    videos = list(media)
    rows = [{
        "messages": [
            {"role": "user", "content": f"<video>Synthetic exercise {index // len(videos)}?"},
            {"role": "assistant", "content": "synthetic response"},
        ],
        "videos": [videos[index % len(videos)]],
    } for index in range(samples)]
    return {
        "dataset_info.json": {registry: copy.deepcopy(handoff.REGISTRY[handoff.DATASET])},
        "train.json": rows,
        "manifest.json": {
            "dataset_name": registry, "samples": samples, "unique_videos": len(media),
            "task_distribution": {"T2": samples},
            "selected_qa_ids": [f"synthetic-{index:04d}" for index in range(samples)],
            "sources": [{
                "canonical_file": "synthetic.json", "canonical_sha256": "a" * 64,
                "selected_samples": samples,
            }],
            "video_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in media.items()},
        },
        **media,
    }


def write_zip(path, files, *, directories=(), extras=()):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for directory in directories:
            archive.mkdir(directory)
        for name, payload in [*files.items(), *extras]:
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            archive.writestr(name, payload)
    return path


def write_training(path, files, *, root="train_1000", extras=()):
    return write_zip(path, {f"{root}/{name}": data for name, data in files.items()},
                     directories=(root, f"{root}/videos"), extras=extras)


def test_read_only_handoff_of_one_thousand_synthetic_rows(tmp_path, code_zip, synthetic_media, capsys):
    train = write_training(tmp_path / "train_1000.zip", training_files(synthetic_media))
    code_dir = tmp_path / "future code"
    work_dir = code_dir / "work"
    model_dir = tmp_path / "unmounted" / "model"
    assert handoff.main([
        "--train-zip", str(train), "--code-zip", str(code_zip), "--code-dir", str(code_dir),
        "--work-dir", str(work_dir), "--model-dir", str(model_dir), "--run-name", "fit01",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["scope"] == "static_archive_and_launch_plan"
    assert result["course_image"] == "ml-course-llamafactory:20261104194308"
    assert result["training"]["rows"] == 1000
    assert result["training"]["unique_videos"] == 2
    assert result["training"]["media_uncompressed_bytes"] == sum(map(len, synthetic_media.values()))
    assert result["training"]["task_distribution"] == {"T2": 1000}
    assert result["training"]["archive_sha256"] == hashlib.sha256(train.read_bytes()).hexdigest()
    with ZipFile(train) as archive:
        for stem, field in (("train", "train"), ("manifest", "manifest"), ("dataset_info", "registry")):
            assert result["training"][f"{field}_sha256"] == hashlib.sha256(
                archive.read(f"train_1000/{stem}.json"),
            ).hexdigest()
    recipe = result["teacher"]["recipe"]
    assert (recipe["seed"], recipe["data_seed"], recipe["num_train_epochs"]) == (42, 42, 1.0)
    assert (recipe["video_fps"], recipe["video_maxlen"], recipe["video_max_pixels"]) == (2.0, 8, 263424)
    assert (recipe["lora_rank"], recipe["lora_alpha"], recipe["bf16"]) == (16, 32, True)
    assert (recipe["val_size"], recipe["packing"], recipe["dataloader_drop_last"]) == (0.0, False, False)
    plan = result["plan"]
    assert plan["expected_updates_if_all_rows_loaded_on_one_device"] == 250
    assert plan["cwd"] == str(code_dir)
    assert plan["argv"] == ["bash", "train/train.sh", str(work_dir / "train_1000")]
    assert plan["environment"] == {"OUTPUT_DIR": str(work_dir / "fit01/adapter"), "MODEL_DIR": str(model_dir)}
    assert plan["runtime_config_overrides"] == {
        "model_name_or_path": str(model_dir), "dataset": "spatial_qa", "dataset_dir": str(work_dir / "train_1000"),
        "media_dir": str(work_dir / "train_1000"), "output_dir": str(work_dir / "fit01/adapter"),
    }
    assert sorted(child.name for child in tmp_path.iterdir()) == ["train_1000.zip"]
    assert "Native loader and actual one-pass budget" in result["pending_checks"]
    assert "Ordered ID-to-row binding against frozen canonical QA" in result["pending_checks"]
    assert "synthetic-0000" not in json.dumps(result)


def test_code_pack_is_private_atomic_and_reproducible(tmp_path, teacher_files):
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    receipt = handoff.package_teacher_code(first, teacher_files)
    handoff.package_teacher_code(second, dict(reversed(list(teacher_files.items()))))
    assert first.read_bytes() == second.read_bytes()
    assert first.stat().st_mode & 0o777 == 0o600
    assert receipt["revision"] == handoff.TEACHER_REVISION
    assert receipt["member_sha256"] == handoff.TEACHER_SHA256
    with ZipFile(first) as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == teacher_files
    snapshot = first.read_bytes()
    with pytest.raises(FileExistsError):
        handoff.package_teacher_code(first, teacher_files)
    with pytest.raises(handoff.HandoffError, match="Teacher SHA-256 mismatch"):
        handoff.package_teacher_code(tmp_path / "bad.zip", teacher_files | {"train/train.sh": b"echo changed"})
    assert first.read_bytes() == snapshot
    assert {path.name for path in tmp_path.iterdir()} == {"first.zip", "second.zip"}


def test_reconcile_order_against_a_separate_frozen_canonical_selection(tmp_path, code_zip, synthetic_media):
    files = training_files(synthetic_media)
    rows, ids = files["train.json"], files["manifest.json"]["selected_qa_ids"]
    reviewed = [{
        "id": ident, "task": "T2", "question": row["messages"][0]["content"].removeprefix("<video>"),
        "answer": row["messages"][1]["content"], "video_path": row["videos"][0],
    } for ident, row in zip(ids, rows)]
    archive = write_training(tmp_path / "aligned.zip", files)
    result = handoff.verify_handoff(archive, code_zip, reviewed_rows=reviewed)
    assert result["training"]["ordered_canonical_binding_checked"] is True
    assert result["plan"]["runtime_config_overrides"]["model_name_or_path"] is None
    assert result["plan"]["unset_environment"] == ["MODEL_DIR"]
    assert "Ordered ID-to-row binding against frozen canonical QA" not in result["pending_checks"]

    rows[0], rows[1] = rows[1], rows[0]
    swapped_rows = write_training(tmp_path / "swapped-rows.zip", files)
    with pytest.raises(handoff.HandoffError, match="canonical content differs"):
        handoff.verify_handoff(swapped_rows, code_zip, reviewed_rows=reviewed)

    rows[0], rows[1] = rows[1], rows[0]
    ids[0], ids[1] = ids[1], ids[0]
    swapped_ids = write_training(tmp_path / "swapped-ids.zip", files)
    with pytest.raises(handoff.HandoffError, match="canonical ID order differs"):
        handoff.verify_handoff(swapped_ids, code_zip, reviewed_rows=reviewed)


@pytest.mark.parametrize("registry", ["spatial_qa_dev", "course_train"])
def test_registry_is_the_fixed_project_alias(tmp_path, code_zip, synthetic_media, registry):
    train = write_training(tmp_path / "underfilled.zip", training_files(synthetic_media, samples=3, registry=registry))
    with pytest.raises(handoff.HandoffError, match="fixed local spatial_qa"):
        handoff.verify_handoff(train, code_zip)


def test_underfilled_and_wrapped_development_package(tmp_path, code_zip, synthetic_media, capsys):
    files = training_files(synthetic_media, samples=27)
    train = write_training(tmp_path / "underfilled.zip", files)
    with pytest.raises(SystemExit) as result:
        handoff.main(["--train-zip", str(train), "--code-zip", str(code_zip)])
    assert result.value.code == 2
    assert "Expected exactly 1000 training rows, found 27" in capsys.readouterr().err

    wrapped = write_training(tmp_path / "wrapped.zip", files, root="r17-development-pilot/dataset")
    with pytest.raises(handoff.HandoffError, match="unexpected ZIP directory"):
        handoff.verify_handoff(wrapped, code_zip)


@pytest.mark.parametrize("member", ["../escape", "/escape", "C:/escape", "train_1000//extra", "train_1000\\extra"])
def test_rejects_unsafe_member_paths(tmp_path, code_zip, synthetic_media, member):
    path = write_training(tmp_path / "bad.zip", training_files(synthetic_media), extras=((member, b"x"),))
    with pytest.raises(handoff.HandoffError, match="unsafe ZIP path"):
        handoff.verify_handoff(path, code_zip)


def test_rejects_symlink_duplicate_and_nul_members(tmp_path, code_zip, synthetic_media):
    files = training_files(synthetic_media)
    symlink = ZipInfo("train_1000/videos/symlink")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    path = write_training(tmp_path / "symlink.zip", files, extras=((symlink, b"../../outside"),))
    with pytest.raises(handoff.HandoffError, match="unsupported ZIP member type"):
        handoff.verify_handoff(path, code_zip)

    with pytest.warns(UserWarning, match="Duplicate name"):
        path = write_training(tmp_path / "duplicate.zip", files, extras=(("train_1000/train.json", b"[]"),))
    with pytest.raises(handoff.HandoffError, match="duplicate ZIP path"):
        handoff.verify_handoff(path, code_zip)

    path = write_training(tmp_path / "nul.zip", files, extras=(("train_1000/extrax", b"payload"),))
    path.write_bytes(path.read_bytes().replace(b"train_1000/extrax", b"train_1000/extra\0"))
    with pytest.raises(handoff.HandoffError, match="unsafe ZIP path"):
        handoff.verify_handoff(path, code_zip)


@pytest.mark.parametrize("setting", [{"num_samples": 1000}, {"hf_hub_url": "synthetic"}, {"file_name": "../train.json"}])
def test_rejects_registry_overrides(tmp_path, code_zip, synthetic_media, setting):
    files = training_files(synthetic_media)
    files["dataset_info.json"]["spatial_qa"].update(setting)
    path = write_training(tmp_path / "bad-registry.zip", files)
    with pytest.raises(handoff.HandoffError, match="fixed local spatial_qa"):
        handoff.verify_handoff(path, code_zip)


def test_rejects_duplicate_json_keys_and_question_with_changed_answer(tmp_path, code_zip, synthetic_media):
    files = training_files(synthetic_media)
    files["train.json"][2]["messages"][0]["content"] = "<video>Ｓｙｎｔｈｅｔｉｃ  EXERCISE 0?"
    files["train.json"][2]["messages"][1]["content"] = "conflicting response"
    train = write_training(tmp_path / "duplicate-question.zip", files)
    with pytest.raises(handoff.HandoffError, match="duplicate normalized question"):
        handoff.verify_handoff(train, code_zip)

    files = training_files(synthetic_media)
    files["dataset_info.json"] = b'{"spatial_qa": {}, "spatial_qa": {}}'
    registry = write_training(tmp_path / "duplicate-key.zip", files)
    with pytest.raises(handoff.HandoffError, match="invalid or ambiguous JSON"):
        handoff.verify_handoff(registry, code_zip)


@pytest.mark.parametrize("mutation,error", [
    ("invalid_token", "expected one user video token"), ("two_roles", "invalid assistant message"),
    ("invalid_video", "portable content-addressed video path"), ("missing_media", "referenced video set"),
    ("tampered_media", "SHA-256 mismatch"), ("repeated_id", "distinct selected QA IDs"),
    ("task_count", "Manifest task counts"), ("source_count", "Manifest canonical source counts"),
])
def test_rejects_train_manifest_and_media_disagreement(tmp_path, code_zip, synthetic_media, mutation, error):
    files = training_files(synthetic_media)
    row = files["train.json"][0]
    manifest = files["manifest.json"]
    video = row["videos"][0]
    if mutation == "invalid_token":
        row["messages"][1]["content"] = "<video>"
    elif mutation == "two_roles":
        row["messages"][1]["role"] = "user"
    elif mutation == "invalid_video":
        row["videos"][0] = "videos/../outside.mp4"
    elif mutation == "missing_media":
        del files[video]
    elif mutation == "tampered_media":
        files[video] += b"tampered"
    elif mutation == "repeated_id":
        manifest["selected_qa_ids"][-1] = manifest["selected_qa_ids"][0]
    elif mutation == "task_count":
        manifest["task_distribution"]["T2"] = 999
    elif mutation == "source_count":
        manifest["sources"][0]["selected_samples"] = 999
    train = write_training(tmp_path / "bad.zip", files)
    with pytest.raises(handoff.HandoffError, match=error):
        handoff.verify_handoff(train, code_zip)


@pytest.mark.parametrize("member,old,new", [
    ("train/train.yaml", b"num_train_epochs: 1.0", b"num_train_epochs: 2.0"),
    ("train/train.sh", b"media_dir=$data", b"media_dir=/different"),
    ("eval/eval.py", b"import", b"# substituted"),
])
def test_rejects_modified_teacher_code(tmp_path, teacher_files, member, old, new):
    changed = teacher_files[member].replace(old, new, 1)
    assert changed != teacher_files[member]
    code = write_zip(tmp_path / "modified-code.zip", teacher_files | {member: changed}, directories=("train", "eval"))
    with pytest.raises(handoff.HandoffError, match=f"Teacher SHA-256 mismatch: {member}"):
        handoff.verify_handoff(tmp_path / "absent-train.zip", code)


@pytest.mark.parametrize("staging", [
    {"code_dir": "../relative"}, {"code_dir": "/gemini//code"}, {"run_name": "../run"},
    {"run_name": "train_1000"}, {"work_dir": "/gemini/code/eval"},
    {"model_dir": "/gemini/code/course_work/run01/adapter"},
])
def test_rejects_invalid_and_overlapping_staging_paths(tmp_path, code_zip, staging):
    with pytest.raises(handoff.HandoffError, match="normalized absolute|portable directory|paths overlap"):
        handoff.verify_handoff(tmp_path / "absent-train.zip", code_zip, **staging)
