"""Rehearse the matched answer-correction study on generated data only. No trainer."""

import argparse
import json
import os
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from correction_contract import (
    POLICY,
    TASK,
    check_execution,
    control_digest,
    digest,
    evaluate,
    project,
    question,
    require,
    training_pair,
    validate_inputs,
    verify_pair,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = "viewer_synthetic"


def status():
    return {
        "scope": "synthetic_rehearsal_only",
        "formal_ready": False,
        "training_supported": False,
        "pending": {
            group: [key for key, value in POLICY[group].items() if value is None]
            for group in ("teacher_inputs", "study_inputs")
        },
    }


def make_clip(path, index):
    """Generate two tiny calibration frames at 0 and 500 ms in a private scratch area."""
    import av
    from PIL import Image, ImageDraw

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=2)
        stream.width, stream.height, stream.pix_fmt = 128, 80, "yuv420p"
        stream.thread_count = 1
        for t in range(2):
            img = Image.new("RGB", (128, 80), (25 + 16 * index, 40 + t * 30, 75))
            x = 25 if (index + t) % 2 == 0 else 103
            ImageDraw.Draw(img).rectangle((x - 10, 28, x + 10, 49), fill="white")
            for packet in stream.encode(av.VideoFrame.from_image(img)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def inspect_clip(path):
    """Decode every frame of a two-frame fixture. This is not a training loader."""
    import av

    samples = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            if not samples:
                origin = frame.pts * frame.time_base
            time = (frame.pts * frame.time_base - origin) * 1000
            require(
                time.denominator == 1 and (frame.width, frame.height) == (128, 80),
                "Fixture timing or resolution drift",
            )
            samples.append(
                {"time_ms": int(time), "rgb_sha256": sha256(frame.to_image().tobytes()).hexdigest()}
            )
    require([s["time_ms"] for s in samples] == [0, 500], "Fixture frame count or timing drift")
    return samples


def fixture(work):
    items, paths = [], {}
    for index in range(8):
        path = work / f"fixture-{index}.mp4"
        make_clip(path, index)
        media = sha256(path.read_bytes()).hexdigest()
        paths[media] = path
        dual = index % 2 == 1
        choices = (
            ["Left then Left", "Left then Right", "Right then Left", "Right then Right"]
            if dual
            else ["Right", "Left"]
        )
        times = [0, 500] if dual else [0]
        stem = "On which side of the image midline is the white square "
        stem += "at 0 and 500 ms, in order?" if dual else "at 0 ms?"
        stem += " Answer with one uppercase option letter only."
        items.append(
            {
                "version": "synthetic-v1",
                "id": f"case-{index}",
                "task": TASK,
                "route": f"fixture-route-{index // 2}",
                "scene": f"fixture-scene-{index}",
                "source": f"fixture-source-{index}",
                "split": "train" if index < 4 else "holdout",
                "source_sha256": media,
                "video_sha256": media,
                "samples": inspect_clip(path),
                "times_ms": times,
                "stem": stem,
                "options": choices,
            }
        )
    return items, paths


def fixture_choices(item):
    # Derive mock choices from the synthetic geometry, without any labeler.
    sides = ("Left", "Right") if len(item["times_ms"]) == 1 else ("Right then Left", "Left then Right")
    return tuple("ABCD"[item["options"].index(side)] for side in sides)


def decisions(items):
    judgments = {}
    train = [x for x in items if x["split"] == "train"]
    for item, verdict in zip(train, "KCXU", strict=True):
        good, bad = fixture_choices(item)
        judgments[item["id"]] = {
            "input_sha256": digest(item),
            "verdict": verdict,
            "initial": bad if verdict == "C" else good,
            "final": good if verdict in "KC" else None,
            "lock_sha256": digest(["mock", item["id"]]),
        }
    return judgments


def mock_controls(rows):
    """Deterministic stand-ins for two separately captured execution traces."""
    plan = {
        k + "_sha256": digest(["mock", k])
        for k in ("base", "initial_state", "runtime", "resolved_config", "sampler", "optimizer")
    }
    trace = [
        {
            "id": item["id"],
            "input_sha256": digest(item),
            "prefix_sha256": digest(question(item)),
            "loss_mask_sha256": digest("mock mask"),
            "answer_tokens": 1,
        }
        for item, _, _ in rows
    ]
    plan.update(seed=0, steps=1, trace=[trace])
    arms = {"B": plan, "C": deepcopy(plan)}
    for arm, controls in arms.items():
        for exposure, (_, initial, final) in zip(controls["trace"][0], rows, strict=True):
            exposure["supervised_choice"] = initial if arm == "B" else final
    return arms


def mock_evaluation(items, base):
    held = [x for x in items if x["split"] == "holdout"]
    checkpoints = {"A": base, "B": digest("mock B"), "C": digest("mock C")}
    decoding = digest("mock decoding")
    runs = {
        a: {
            "arm": a,
            "model_sha256": model,
            "decoding_sha256": decoding,
            "holdout_sha256": digest(held),
            "predictions": [],
        }
        for a, model in checkpoints.items()
    }
    references = {}
    for i, item in enumerate(held):
        good, bad = fixture_choices(item)
        references[item["id"]] = {
            "input_sha256": digest(item),
            "answer": good,
            "locks": [digest([item["id"], k]) for k in range(2)],
        }
        # Two improvements, one regression and one joint miss. A and B each include a format failure.
        mock = {"A": [good, bad, good, None], "B": [bad, "?", good, bad], "C": [good, good, bad, bad]}
        for arm, run in runs.items():
            run["predictions"].append(
                {"id": item["id"], "input_sha256": digest(item), "prediction": mock[arm][i]}
            )
    return references, runs, checkpoints, decoding


def export_fixture(target, rows, paths, arm):
    """Use the pinned course serializer directly, preserving the separate task definition."""
    from spatial_pipeline.qa.dataset import copy_video, new_dataset
    from spatial_pipeline.qa.llamafactory import write_sharegpt

    with new_dataset(target) as staging:
        samples = []
        for (item, _, _), row in zip(rows, project(rows, arm), strict=True):
            media = item["video_sha256"]
            rel = copy_video(paths[media], staging, media)
            samples.append(({"question": question(item), "answer": row["messages"][1]["content"]}, rel))
        write_sharegpt(staging, DATASET, samples)


def inspect_package(target, rows):
    """Reconcile the actual package with the frozen order and media before preflight."""
    info = json.loads((target / "dataset_info.json").read_bytes())
    expected = {
        "file_name": "train.json",
        "formatting": "sharegpt",
        "columns": {"messages": "messages", "videos": "videos"},
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
    require(info == {DATASET: expected}, "Dataset registration drift")
    records = json.loads((target / "train.json").read_bytes())
    require(isinstance(records, list) and len(records) == len(rows) > 0, "Training row count drift")
    expected_files = {"dataset_info.json", "train.json"}
    for (item, _, _), record in zip(rows, records, strict=True):
        media = item["video_sha256"]
        rel = f"videos/{media}.mp4"
        require(record["videos"] == [rel], "Unexpected media path or ordering")
        clip = target / rel
        require(
            clip.resolve() == target.resolve() / rel and sha256(clip.read_bytes()).hexdigest() == media,
            "Media digest or confinement failure",
        )
        require(inspect_clip(clip) == item["samples"], "Sample drift")
        expected_files.add(rel)
    files = {p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()}
    require(
        files == expected_files and not any(p.is_symlink() for p in target.rglob("*")),
        "Extraneous file or symlink",
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "gemini_demo/scripts/preflight.py"),
            "--data",
            str(target),
            "--dataset",
            DATASET,
        ],
        check=True,
        capture_output=True,
        env={**os.environ, "PYTHONOPTIMIZE": "0"},
    )
    return records


def rehearse(work):
    items, paths = fixture(work)
    frozen = validate_inputs(items)
    judgments = decisions(items)
    rows, changed, counts = training_pair(items, frozen, judgments, digest(judgments))
    plans = mock_controls(rows)
    plan_digest = control_digest(plans["B"])
    arms = {}
    for arm in ("B", "C"):
        export_fixture(work / arm, rows, paths, arm)
        arms[arm] = inspect_package(work / arm, rows)
    identifiable = verify_pair(rows, changed, arms)
    base = check_execution(rows, plans, plan_digest)
    summary = dict(
        status(),
        fixture_only=True,
        training_decisions=counts,
        retained_per_arm=len(rows),
        answer_changes=len(changed),
        instructor_preflights=2,
        input_sha256=frozen,
        training_invocations=0,
        model_invocations=0,
    )
    if not identifiable or base is None:
        return dict(summary, correction_effect="unidentifiable", scores=None)
    scoring = mock_evaluation(items, base)
    scores = evaluate(items, frozen, *scoring, base_sha256=base, gold_sha256=digest(scoring[0]))
    require(scores["overall"]["c_minus_b_pp"] == 25.0, "Unexpected fixture arithmetic")
    return dict(summary, synthetic_arithmetic=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["status", "rehearse"])
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.umask(0o077)
    if args.command == "rehearse":
        with TemporaryDirectory(prefix="viewer-fixture-") as d:
            result = rehearse(Path(d))
    else:
        result = status()
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
