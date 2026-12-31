"""Read-only handoff check for the course's first formal training package.

This checks the project profile of the pinned teacher export. The archive
manifest's IDs are in canonical traversal order. The training rows have no
IDs. The Python API can reconcile both sequences against an independently
frozen selection. The receipt records exact bytes and a proposed launch
configuration. Runtime loader behavior, visual support, dataset eligibility
and model identity need separate evidence.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import TemporaryDirectory
from unicodedata import normalize
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo
import zlib

import yaml


TEACHER_REVISION = "6d4537e3f816eb92e941a938a8d62a515fa4deb1"
TEACHER_SHA256 = {
    "eval/eval.py": "7e30b1959f36321c1b3c16411d9ca6ae0c7897437285554ecc9d551bbb536e10",
    "eval/eval.sh": "2bea1840a51ea427c88acea202b556073ba0e4934738fbdff73e35320fe577d9",
    "eval/score.py": "73baecfac106ee099de62a8a56980cae92f0837c7f60a62a4ea2636b1cfb47ca",
    "train/train.sh": "147e7f5af4eb2c17f52653369e4a0bb30aec970e2760def86b87a03d59650e44",
    "train/train.yaml": "1735d13931a688f82a432c6ad82799bf11cd5cf93af8c7279a579946383b4404",
}
COURSE_IMAGE = "ml-course-llamafactory:20261104194308"
TRAIN_ROOT = "train_1000"
SAMPLES = 1000
TASKS = {"T1", "T2", "T3", "T4"}
DATASET = "spatial_qa"  # The project selects this alias from the two accepted by train.sh.
REGISTRY = {DATASET: {
    "file_name": "train.json", "formatting": "sharegpt",
    "columns": {"messages": "messages", "videos": "videos"},
    "tags": {
        "role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant",
    },
}}
TRAIN_FILES = {f"{TRAIN_ROOT}/{name}" for name in ("dataset_info.json", "train.json", "manifest.json")}
SHA256 = re.compile(r"[0-9a-f]{64}")
VIDEO_PATH = re.compile(r"videos/([0-9a-f]{64})\.(?:mp4|m4v|mov|mkv|avi|webm)")
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_CODE_BYTES = 1024 * 1024
RECIPE = {
    "model_name_or_path": "Qwen/Qwen2.5-VL-3B-Instruct",
    "trust_remote_code": False, "template": "qwen2_vl", "flash_attn": "fa2",
    "bf16": True, "fp16": False,
    "video_fps": 2.0, "video_maxlen": 8, "video_max_pixels": 263424,
    "stage": "sft", "do_train": True, "do_eval": False,
    "finetuning_type": "lora", "lora_target": "all", "lora_rank": 16,
    "lora_alpha": 32, "lora_dropout": 0.0, "freeze_vision_tower": True,
    "freeze_multi_modal_projector": True, "freeze_language_model": False,
    "dataset": DATASET, "cutoff_len": 4096, "train_on_prompt": False,
    "ignore_pad_token_for_loss": True, "packing": False, "val_size": 0.0,
    "preprocessing_num_workers": 8, "preprocessing_batch_size": 16,
    "num_train_epochs": 1.0, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True, "disable_gradient_checkpointing": False,
    "dataloader_num_workers": 4, "dataloader_drop_last": False, "seed": 42, "data_seed": 42,
    "optim": "adamw_torch", "learning_rate": 1.0e-4, "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.0, "weight_decay": 0.0, "max_grad_norm": 1.0,
    "save_strategy": "steps", "save_steps": 50, "save_safetensors": True,
}


class HandoffError(ValueError):
    """The supplied artifacts or staging paths do not meet the static profile."""


def _require(condition, message):
    if not condition:
        raise HandoffError(message)


def _path_text(value):
    return isinstance(value, str) and not any(
        char in "\\:" or ord(char) < 32 or ord(char) == 127 for char in value
    )


def _relative(value):
    return _path_text(value) and PurePosixPath(value).as_posix() == value and all(
        part not in {"", ".", ".."} for part in value.split("/")
    )


def _video_member(name):
    relative = name.removeprefix(f"{TRAIN_ROOT}/")
    return relative != name and VIDEO_PATH.fullmatch(relative) is not None


def _members(archive, directories, is_file, *, limit, label):
    entries = archive.infolist()
    _require(len(entries) <= limit, f"{label}: too many ZIP members")
    seen, files = set(), {}
    for entry in entries:
        name = entry.orig_filename
        directory = name.endswith("/")
        clean = name[:-1] if directory else name
        _require(_relative(clean), f"{label}: unsafe ZIP path")
        _require(clean not in seen, f"{label}: duplicate ZIP path")
        seen.add(clean)
        unix_type = stat.S_IFMT(entry.external_attr >> 16)
        mode = stat.S_IFDIR if directory else stat.S_IFREG
        _require(unix_type in {0, mode}, f"{label}: unsupported ZIP member type")
        _require(entry.flag_bits & 1 == 0, f"{label}: encrypted ZIP member")
        _require(entry.compress_type in {ZIP_STORED, ZIP_DEFLATED}, f"{label}: unsupported ZIP compression")
        if directory:
            _require(clean in directories and entry.file_size == 0, f"{label}: unexpected ZIP directory")
        else:
            _require(entry.external_attr & 0x10 == 0, f"{label}: ZIP file has directory attributes")
            _require(is_file(clean), f"{label}: unexpected ZIP file")
            files[clean] = entry
    return files


@contextmanager
def _read_archive(path, label):
    try:
        with Path(path).open("rb") as stream, ZipFile(stream) as archive:
            yield archive, stream
    except (OSError, BadZipFile, NotImplementedError, EOFError, zlib.error) as error:
        raise HandoffError(f"{label}: cannot read ZIP or member data ({type(error).__name__})") from error


def _archive_hash(stream):
    stream.seek(0)
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _json_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _nonfinite(_):
    raise ValueError("non-finite JSON number")


def _json_member(archive, entry, label):
    _require(0 < entry.file_size <= MAX_JSON_BYTES, f"{label}: invalid JSON size")
    raw = archive.read(entry)
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object, parse_constant=_nonfinite)
    except (ValueError, RecursionError) as error:
        raise HandoffError(f"{label}: invalid or ambiguous JSON") from error
    return value, _hash(raw)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _row(row, number):
    label = f"Training row {number}"
    _require(isinstance(row, dict) and row.keys() == {"messages", "videos"}, f"{label}: expected ShareGPT fields")
    messages, videos = row["messages"], row["videos"]
    _require(isinstance(messages, list) and len(messages) == 2, f"{label}: expected two messages")
    for message, role in zip(messages, ("user", "assistant")):
        _require(
            isinstance(message, dict) and message.keys() == {"role", "content"}
            and message["role"] == role and _text(message["content"]),
            f"{label}: invalid {role} message",
        )
    question, answer = (message["content"] for message in messages)
    _require(question.count("<video>") == 1 and "<video>" not in answer, f"{label}: expected one user video token")
    _require(
        not any(token in content for token in ("<image>", "<audio>") for content in (question, answer)),
        f"{label}: unexpected media token",
    )
    plain = " ".join(normalize("NFKC", question.replace("<video>", "")).casefold().split())
    _require(bool(plain), f"{label}: empty question")
    _require(
        isinstance(videos, list) and len(videos) == 1 and isinstance(videos[0], str)
        and VIDEO_PATH.fullmatch(videos[0]) is not None,
        f"{label}: expected one portable content-addressed video path",
    )
    return videos[0], plain


def _manifest_check(manifest, media):
    _require(isinstance(manifest, dict) and manifest.keys() == {
        "dataset_name", "samples", "unique_videos", "task_distribution", "selected_qa_ids", "sources", "video_sha256",
    }, "Manifest differs from the teacher export schema")
    _require(manifest["dataset_name"] == DATASET and type(manifest["samples"]) is int
             and manifest["samples"] == SAMPLES, "Manifest dataset or sample count differs")
    _require(type(manifest["unique_videos"]) is int and manifest["unique_videos"] == len(media),
             "Manifest unique video count differs")
    _require(manifest["video_sha256"] == media, "Manifest video hashes differ from the row paths")
    ordered_ids = manifest["selected_qa_ids"]
    _require(isinstance(ordered_ids, list) and len(ordered_ids) == SAMPLES
             and all(_text(value) for value in ordered_ids) and len(set(ordered_ids)) == SAMPLES,
             "Manifest must contain 1,000 distinct selected QA IDs")
    tasks = manifest["task_distribution"]
    _require(isinstance(tasks, dict) and tasks.keys() <= TASKS
             and all(type(count) is int and count > 0 for count in tasks.values())
             and sum(tasks.values()) == SAMPLES, "Manifest task counts do not sum to 1,000")
    sources = manifest["sources"]
    _require(isinstance(sources, list) and bool(sources), "Manifest lacks canonical source receipts")
    for source in sources:
        _require(isinstance(source, dict) and source.keys() == {
            "canonical_file", "canonical_sha256", "selected_samples",
        }, "Invalid canonical source receipt")
        name, digest, count = (source[key] for key in ("canonical_file", "canonical_sha256", "selected_samples"))
        _require(_relative(name) and "/" not in name and isinstance(digest, str) and SHA256.fullmatch(digest)
                 and type(count) is int and count >= 0, "Invalid canonical source receipt")
    _require(sum(source["selected_samples"] for source in sources) == SAMPLES,
             "Manifest canonical source counts do not sum to 1,000")


def _check_reviewed_rows(reviewed, rows, manifest):
    _require(isinstance(reviewed, (list, tuple)) and len(reviewed) == SAMPLES,
             "Frozen canonical selection must contain 1,000 ordered rows")
    tasks = Counter()
    for number, (expected, actual, ident) in enumerate(zip(reviewed, rows, manifest["selected_qa_ids"]), 1):
        _require(isinstance(expected, dict) and all(_text(expected.get(key)) for key in (
            "id", "task", "question", "answer", "video_path",
        )) and expected["id"] == ident, f"Frozen canonical ID order differs at row {number}")
        projected = {
            "messages": [
                {"role": "user", "content": "<video>" + expected["question"]},
                {"role": "assistant", "content": expected["answer"]},
            ],
            "videos": [expected["video_path"]],
        }
        _require(actual == projected, f"Frozen canonical content differs at row {number}")
        tasks[expected["task"]] += 1
    _require(tasks == manifest["task_distribution"], "Frozen canonical task counts differ")


def _verify_training(path, reviewed_rows):
    with _read_archive(path, "Training archive") as (archive, stream):
        files = _members(
            archive, {TRAIN_ROOT, f"{TRAIN_ROOT}/videos"},
            lambda name: name in TRAIN_FILES or _video_member(name),
            limit=SAMPLES + 5, label="Training archive",
        )
        _require(TRAIN_FILES <= files.keys(), f"Training archive must contain the {TRAIN_ROOT}/ export")
        registry, registry_pin = _json_member(archive, files[f"{TRAIN_ROOT}/dataset_info.json"], "Registry")
        _require(registry == REGISTRY, "Registry must be the fixed local spatial_qa ShareGPT registration")
        rows, rows_pin = _json_member(archive, files[f"{TRAIN_ROOT}/train.json"], "Training rows")
        _require(isinstance(rows, list), "Training rows must be a JSON array")
        _require(len(rows) == SAMPLES, f"Expected exactly {SAMPLES} training rows, found {len(rows)}")

        media, questions = {}, set()
        for number, row in enumerate(rows, 1):
            video, question = _row(row, number)
            digest = VIDEO_PATH.fullmatch(video)[1]
            key = digest, question
            _require(key not in questions, f"Training row {number}: duplicate normalized question on the same video")
            questions.add(key)
            media[video] = digest
        _require(len(set(media.values())) == len(media), "Training archive has multiple names for identical video bytes")
        video_members = {f"{TRAIN_ROOT}/{video}" for video in media}
        _require(files.keys() == TRAIN_FILES | video_members, "Training ZIP media do not match the referenced video set")

        manifest, manifest_pin = _json_member(archive, files[f"{TRAIN_ROOT}/manifest.json"], "Manifest")
        _manifest_check(manifest, media)
        if reviewed_rows is not None:
            _check_reviewed_rows(reviewed_rows, rows, manifest)
        media_bytes = 0
        for index, (video, expected) in enumerate(sorted(media.items()), 1):
            entry = files[f"{TRAIN_ROOT}/{video}"]
            _require(entry.file_size > 0, f"Video member {index}: empty file")
            with archive.open(entry) as payload:
                digest = hashlib.file_digest(payload, "sha256").hexdigest()
            _require(digest == expected, f"Video member {index}: SHA-256 mismatch")
            media_bytes += entry.file_size

        return {
            "archive_sha256": _archive_hash(stream), "root": TRAIN_ROOT, "dataset": DATASET,
            "rows": len(rows), "unique_videos": len(media), "media_uncompressed_bytes": media_bytes,
            "task_distribution": manifest["task_distribution"],
            "registry_sha256": registry_pin, "train_sha256": rows_pin, "manifest_sha256": manifest_pin,
            "ordered_canonical_binding_checked": reviewed_rows is not None,
        }


def _verify_code(path):
    with _read_archive(path, "Teacher code archive") as (archive, stream):
        files = _members(
            archive, {"train", "eval"}, TEACHER_SHA256.__contains__,
            limit=len(TEACHER_SHA256) + 2, label="Teacher code archive",
        )
        _require(files.keys() == TEACHER_SHA256.keys(), "Teacher code archive must contain all five pinned files")
        content = {}
        for name, expected in TEACHER_SHA256.items():
            _require(0 < files[name].file_size <= MAX_CODE_BYTES, f"Invalid pinned file size: {name}")
            content[name] = archive.read(files[name])
            _require(_hash(content[name]) == expected, f"Teacher SHA-256 mismatch: {name}")

        recipe = yaml.safe_load(content["train/train.yaml"])
        _require(all(type(recipe.get(key)) is type(value) and recipe[key] == value for key, value in RECIPE.items()),
                 "Teacher training recipe has unexpected settings")
        _require("max_steps" not in recipe and "max_samples" not in recipe and "quantization_bit" not in recipe,
                 "Teacher training recipe includes an unexpected override")
        return {
            "revision": TEACHER_REVISION, "archive_sha256": _archive_hash(stream),
            "member_sha256": TEACHER_SHA256.copy(), "recipe": recipe,
        }


def package_teacher_code(destination, files):
    """Write a new private ZIP from bytes previously read from the pinned Git tree.

    Pass a mapping keyed by the five paths in TEACHER_SHA256. Check every byte
    before writing and verify the staged archive before publishing it atomically.
    """
    _require(files.keys() == TEACHER_SHA256.keys(), "Provide exactly the five pinned teacher files")
    content = dict(files)
    for name, expected in TEACHER_SHA256.items():
        _require(isinstance(content[name], bytes) and _hash(content[name]) == expected,
                 f"Teacher SHA-256 mismatch: {name}")

    destination = Path(destination)
    with TemporaryDirectory(prefix=".teacher-code-", dir=destination.parent) as directory:
        staging = Path(directory) / "course_code.zip"
        with ZipFile(staging, "x", compression=ZIP_DEFLATED) as archive:
            for name, payload in sorted(content.items()):
                info = ZipInfo(name)
                info.create_system = 3
                permissions = 0o755 if name.endswith(".sh") else 0o644
                info.external_attr = (stat.S_IFREG | permissions) << 16
                archive.writestr(info, payload, compress_type=ZIP_DEFLATED)
        staging.chmod(0o600)
        receipt = _verify_code(staging)
        os.link(staging, destination)
    return receipt


def _absolute(value, label):
    value = os.fspath(value)
    _require(_path_text(value) and value.startswith("/") and _relative(value[1:]),
             f"{label} must be a normalized absolute POSIX path")
    return PurePosixPath(value)


def _launch_plan(code_dir, work_dir, run_name, model_dir, recipe):
    code = _absolute(code_dir, "Code directory")
    work = _absolute(work_dir, "Work directory")
    _require(isinstance(run_name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_name),
             "Run name must be a single portable directory name")
    train, output = work / TRAIN_ROOT, work / run_name / "adapter"
    code_roots = [code / "train", code / "eval"]
    _require(not any(work.is_relative_to(root) for root in code_roots)
             and not any(root.is_relative_to(train) or root.is_relative_to(output) for root in code_roots)
             and not output.is_relative_to(train), "Proposed staging paths overlap")

    runtime_env = {"OUTPUT_DIR": str(output)}
    if model_dir is not None:
        model = _absolute(model_dir, "Model directory")
        _require(not any(model.is_relative_to(path) or path.is_relative_to(model)
                         for path in (train, output, *code_roots)), "Proposed staging paths overlap the model")
        runtime_env["MODEL_DIR"] = str(model)
    overrides = {"dataset": DATASET, "dataset_dir": str(train), "media_dir": str(train), "output_dir": str(output)}
    return {
        "code_extract_dir": str(code), "training_extract_dir": str(work),
        "cwd": str(code), "argv": ["bash", "train/train.sh", str(train)], "environment": runtime_env,
        "unset_environment": ["MODEL_DIR"] if model_dir is None else [],
        "teacher_config": str(code / "train/train.yaml"), "runtime_config_overrides": overrides | {
            "model_name_or_path": runtime_env.get("MODEL_DIR"),
        },
        "model_resolution": "explicit MODEL_DIR" if model_dir is not None else "teacher mount discovery",
        "expected_updates_if_all_rows_loaded_on_one_device": SAMPLES // (
            recipe["per_device_train_batch_size"] * recipe["gradient_accumulation_steps"]
        ),
    }


def verify_handoff(
    train_zip, code_zip, *, code_dir="/gemini/code", work_dir="/gemini/code/course_work",
    run_name="run01", model_dir=None, reviewed_rows=None,
):
    """Inspect both ZIPs without extraction, model access or command execution.

    Optional reviewed rows must be the separately authenticated selected QA in
    canonical traversal order with video paths already relocated by digest.
    The exporter traverses canonical files, using the ID selection as a set.
    """
    code = _verify_code(code_zip)
    plan = _launch_plan(code_dir, work_dir, run_name, model_dir, code["recipe"])
    pending = [
        "Installed course image and mounted checkpoint identity", "Archive extraction and output freshness",
        "Full media decode and native frame sampling", "Dataset eligibility, split isolation and visual evidence",
        "Native loader and actual one-pass budget", "GPU allocation, training and evaluation",
    ]
    if reviewed_rows is None:
        pending.append("Ordered ID-to-row binding against frozen canonical QA")
    return {
        "scope": "static_archive_and_launch_plan", "course_image": COURSE_IMAGE,
        "teacher": code, "training": _verify_training(train_zip, reviewed_rows), "plan": plan,
        "pending_checks": pending,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, required=True)
    parser.add_argument("--code-zip", type=Path, required=True)
    parser.add_argument("--code-dir", default="/gemini/code", help="proposed code extraction directory")
    parser.add_argument("--work-dir", default="/gemini/code/course_work", help="proposed private work directory")
    parser.add_argument("--run-name", default="run01")
    parser.add_argument("--model-dir", help="proposed MODEL_DIR for the official runner")
    args = parser.parse_args(argv)
    try:
        result = verify_handoff(**vars(args))
    except HandoffError as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
